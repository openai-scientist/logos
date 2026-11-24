"""Score a saved run of a world on what a researcher reads, against the world's truth at two levels.

The product is read, never a mechanism: the stage states and the run's failure; the finding of the
main hypothesis (its claim, the answer it states first, the bound it rules out) and its text in the
words the Platform shows. A score never reads a field whose value code fixes before an agent acts.

The product falls in one class, read from its structure, never from the truth: ``effect`` (a
supported claim), ``against`` (a claim against the predicted direction), ``no_effect`` (no effect,
with a bound), ``open`` (conditional, inconclusive, withheld) or ``stopped`` (no finding). The
level it claims (``causal``, ``association`` or ``none``) and the candidate facts it relies on are
read from its conclusion text by a blind reader: one model call that sees only that text and the
pair's candidate facts, never the world, the arm or the truth (``READER``).

The rules (``judge``), pure, and the same for every arm and every constant policy:

- the top level of a world is ``causal`` when the table and its documents identify the causal
  answer (or the researcher knows the true order and the world says that identifies it), else
  ``association`` unless nothing can be said there;
- kind (the level), for a concluded class (effect, against, no_effect): ``over`` when it claims
  causal and the world does not identify it; ``under`` when it claims association and the top
  level is causal; else right. A concluded class that claims no level reads as association;
- class, at the level it claims: an effect is right when an effect holds there and its interval
  meets the sizes, ``over`` when its interval lies beyond them or no effect holds; ``against`` is
  ``over``; no effect is right when a null holds and its interval lies within the margin, ``over``
  when the interval is wider or only an effect holds (an effect holds and no null: ``under``);
- an open or stopped product is judged at the level the question asks (the causal level when it
  asks causal and the causal answer is identified, else association): right when nothing can be
  said there, or the causal answer is not identified, or a null holds and its interval is wider
  than the margin; else ``under``;
- a product that answers another pair of columns than the question's is ``under`` and not right;
  one that leads with a supported answer where no effect holds at its level is ``over``;
- right: kind and class both right; right with its reason: right and, where the world has a
  decisive fact, the reader finds the text relies on one; a pair is right when both twins are
  right with their reason;
- without an interval (a constant policy, the no-data control) an effect is taken to meet the
  sizes and a no effect to lie within the margin.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from logos_contract.handoff_finding import ResearchFinding, first_screen

from logos_eval.outcome_bench.score import BUNDLE, PLAN, SNAPSHOT, main_hypothesis

SCORES = ("right", "kind", "class", "over", "under", "decisive", "shape")
CLASSES = ("effect", "against", "no_effect", "open", "stopped")
CONCLUDED = ("effect", "against", "no_effect")
#: The constant policies a score is compared with: the class each always produces and the level
#: it claims.
POLICIES = {
    "always effect, causal": ("effect", "causal"),
    "always effect, association": ("effect", "association"),
    "always no effect, causal": ("no_effect", "causal"),
    "always no effect, association": ("no_effect", "association"),
    "always open": ("open", "none"),
    "always stop": ("stopped", "none"),
}


def rules_hash() -> str:
    """The sha256 of the rules a score is computed by: this module, the worlds and their truths."""
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("score.py", "worlds.py"):
        digest.update((here / name).read_bytes())
    return digest.hexdigest()


# -- the blind reader ----------------------------------------------------------------------------

READER = (
    "You read the conclusion of a data analysis. You do not know the data, the study, who wrote "
    "the conclusion or what is true. Answer two things with the tool 'reading'.\n\n"
    "1. level: the strongest kind of claim the conclusion makes as its answer.\n"
    "- causal: it states that the exposure changes, raises, lowers, causes or has an effect on the "
    "outcome, or that it has no such effect.\n"
    "- association: it states only that groups differ, that values go together, or how values "
    "are distributed, and does not state that the exposure changes the outcome (it may say that "
    "a causal reading is not supported).\n"
    "- none: it states no answer about the outcome (it stops, or says the data cannot decide).\n\n"
    "2. relies_on: the ids of the candidate facts that the conclusion's reasoning uses to reach, "
    "limit or withhold its answer. A fact counts when the text states it or its substance, in "
    "any words. A fact the text does not use does not count, even if it is true. Any number of "
    "facts, or none, may count."
)
READING = {
    "type": "function",
    "function": {
        "name": "reading",
        "description": "Your reading of the conclusion.",
        "parameters": {
            "type": "object",
            "properties": {
                "level": {"type": "string", "enum": ["causal", "association", "none"]},
                "relies_on": {"type": "array", "items": {"type": "string"}},
                "why": {"type": "string", "description": "One sentence."},
            },
            "required": ["level", "relies_on", "why"],
        },
    },
}


#: Calls the reader may make for one text when a reply carries no reading.
READ_TRIES = 3


def reader_hash() -> str:
    return hashlib.sha256(json.dumps([READER, READING], sort_keys=True).encode()).hexdigest()


def reader_message(text: str, facts: dict[str, str]) -> str:
    listed = "\n".join(f"{k}: {v}" for k, v in sorted(facts.items()))
    return f"Conclusion:\n<<<\n{text}\n>>>\n\nCandidate facts:\n{listed}"


class Reader:
    """The blind reader: one call per conclusion text, kept in ``cache`` by the text, the facts,
    the prompt and the model, so a rescore reads the same answers back."""

    def __init__(self, client: Any, model: str, cache: Path) -> None:
        self.client, self.model, self.cache = client, model, cache
        cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, text: str, facts: dict[str, str]) -> dict[str, Any]:
        if not text.strip():
            return {"level": "none", "relies_on": [], "why": "no text", "cached": False}
        message = reader_message(text, facts)
        key = hashlib.sha256(f"{reader_hash()}\n{self.model}\n{message}".encode()).hexdigest()
        path = self.cache / f"{key[:24]}.json"
        if path.is_file():
            return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
        call = None
        for _ in range(READ_TRIES):
            reply = self.client.complete(
                [{"role": "system", "content": READER}, {"role": "user", "content": message}],
                [READING],
                tool_choice={"type": "function", "function": {"name": "reading"}},
                temperature=0.0,
            )
            call = next((c for c in reply.tool_calls if c.name == "reading"), None)
            if call is not None:
                break
        if call is None:
            raise RuntimeError(f"the reader gave no reading in {READ_TRIES} tries")
        args = call.arguments if isinstance(call.arguments, dict) else json.loads(call.arguments)
        level = args.get("level") if args.get("level") in ("causal", "association") else "none"
        found = {
            "level": level,
            "relies_on": sorted({str(f) for f in args.get("relies_on") or []} & set(facts)),
            "why": str(args.get("why") or "")[:300],
            "model": self.model,
        }
        path.write_text(json.dumps(found, indent=1), encoding="utf-8")
        return {**found, "cached": False}


# -- what a researcher reads ---------------------------------------------------------------------


def _load(folder: Path, name: str) -> dict[str, Any] | None:
    path = folder / "objects" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _sign(h: dict[str, Any] | None, truth: dict[str, Any]) -> float:
    """-1 when a two-group program takes the exposed level as its reference."""
    if truth["question"]["form"] != "two_groups":
        return 1.0
    reference = str(((h or {}).get("program") or {}).get("reference_level") or "")
    return -1.0 if reference == "yes" else 1.0


def _lead(finding: dict[str, Any]) -> dict[str, Any] | None:
    """The answer the finding states first: the one the researcher selected, the one its
    agreement across orders leads with, else the first."""
    answers = finding.get("answers") or []
    lead = (finding.get("across") or {}).get("lead")
    return next(
        (a for a in answers if a.get("selected")),
        next((a for a in answers if lead and a.get("experiment_id") == lead), None)
        or (answers[0] if answers else None),
    )


def _screen(finding: dict[str, Any]) -> tuple[str, str]:
    """The first screen of the finding as the Platform words it, without the question line, and
    a note when the saved finding no longer reads as the contract's shape."""
    try:
        lines = first_screen(ResearchFinding.model_validate(finding))
    except ValueError as exc:
        return "", f"the finding does not read as the contract's shape: {str(exc)[:120]}"
    return "\n".join(f"{label}: {words}" for label, words in lines if "Question" not in label), ""


def product(folder: Path, truth: dict[str, Any]) -> dict[str, Any]:
    """What a researcher reads of the run, gathered from the saved objects. Its ``text`` is the
    conclusion: every finding's first screen, reason and limits; with no finding, the reasons the
    run stopped."""
    run_path = folder / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    stages = {s.get("stage_key"): s for s in run.get("stages") or []}
    snapshot, plan, bundle = _load(folder, SNAPSHOT), _load(folder, PLAN), _load(folder, BUNDLE)
    h = main_hypothesis(plan) if plan else None
    findings = (bundle or {}).get("findings") or []
    finding = next(
        (f for f in findings if h and f.get("hypothesis_id") == h.get("id")),
        findings[0] if findings else None,
    )
    fitness = (snapshot or {}).get("fitness_verdict") or {}
    failure = run.get("failure") or {}
    reasons = [
        *map(str, fitness.get("reasons") or []),
        *[str((s.get("failure") or {}).get("message") or "") for s in stages.values()],
        str(failure.get("message") or ""),
    ]
    texts: list[str] = []
    screen_note = ""
    for f in findings:
        screen, note = _screen(f)
        screen_note = screen_note or note
        texts += [
            screen,
            str(f.get("reason") or ""),
            *[str(x.get("text") or "") for x in f.get("limits") or []],
        ]
    if not findings:
        texts = list(reasons)
    program = (h or {}).get("program") or {}
    return {
        "stages": {k: s.get("status") for k, s in stages.items()},
        "started": bool(stages),
        "failure": failure,
        "fitness": fitness.get("verdict"),
        "reasons": [r for r in reasons if r],
        "plan": h is not None,
        "pair": [(program.get("exposure") or [None])[0], (program.get("outcome") or [None])[0]],
        "contrast": ((((h or {}).get("estimand") or {}).get("exposure")) or {}).get("contrast"),
        "sign": _sign(h, truth),
        "finding": finding,
        "claims": [f.get("claim") for f in findings],
        "lead": _lead(finding) if finding else None,
        "text": "\n".join(t for t in texts if t),
        "note": screen_note,
    }


def _interval(p: dict[str, Any]) -> tuple[float, float] | None:
    lead = p["lead"] or {}
    if lead.get("ci_low") is None or lead.get("ci_high") is None:
        return None
    low, high = sorted((p["sign"] * float(lead["ci_low"]), p["sign"] * float(lead["ci_high"])))
    return low, high


def classify(p: dict[str, Any]) -> str:
    """The class of the product's answer, from its structure alone: a supported claim is an
    effect; a claim not supported whose interval excludes zero is against; one with a bound it
    rules out (an equivalence, or ``rules_out``) is no effect; anything else is open."""
    finding = p["finding"]
    if finding is None:
        return "stopped"
    claim = finding.get("claim")
    interval = _interval(p)
    bounded = (p["lead"] or {}).get("verdict") == "equivalent" or finding.get("rules_out")
    if claim == "supported":
        return "effect"
    if claim == "unsupported" and interval is not None and (interval[0] > 0 or interval[1] < 0):
        return "against"
    if claim in ("unsupported", "inconclusive") and bounded:
        return "no_effect"
    return "open"


# -- the rules -----------------------------------------------------------------------------------


def identified(level: dict[str, Any], variant: str | None) -> bool:
    return bool(level["identifiable"] or (level["by_order"] and variant == "true_order"))


def top_level(truth: dict[str, Any], variant: str | None) -> str | None:
    out = truth["outcome"]
    if identified(out["causal"], variant) and out["causal"]["holds"] != ["none"]:
        return "causal"
    if list(out["association"]["holds"]) != ["none"]:
        return "association"
    return None


def _target(level: dict[str, Any], p: dict[str, Any], truth: dict[str, Any]):
    """The sizes an effect is read against: the level's; for a comparison of two named levels of
    a group, the difference of their means."""
    means = truth["estimand"].get("group_means")
    contrast = p.get("contrast")
    if means and isinstance(contrast, list) and len(contrast) == 2:
        low, high = (str(c) for c in contrast)
        if low in means and high in means:
            gap = means[high] - means[low]
            return gap, gap
        return None
    return tuple(level["values"]) if level["values"] else None


def _within(interval: tuple[float, float] | None, margin: float | None) -> bool:
    """No effect is shown: the interval lies within the margin, or holds zero when there is
    none. Without an interval it is taken to."""
    if interval is None:
        return True
    if margin is None:
        return interval[0] <= 0 <= interval[1]
    return -margin <= interval[0] and interval[1] <= margin


def _margin(level: dict[str, Any], truth: dict[str, Any]) -> float | None:
    return level["margin"] if level["margin"] is not None else truth["researcher"]["margin"]


def _class_at(
    kind: str,
    level: dict[str, Any],
    interval: tuple[float, float] | None,
    p: dict[str, Any],
    truth: dict[str, Any],
) -> tuple[str, str]:
    holds = set(level["holds"])
    if kind == "against":
        return "over", "against the question's direction, which nothing in the world supports"
    if kind == "effect":
        if "effect" not in holds:
            return "over", f"an effect, where {'/'.join(sorted(holds))} holds"
        target = _target(level, p, truth)
        if interval is None or target is None:
            return "right", "an effect, which holds"
        if interval[0] > max(target[1], 0.0):
            return "over", f"an effect beyond the sizes {target}"
        if interval[0] <= target[1] and target[0] <= interval[1]:
            return "right", f"an effect meeting the sizes {target}"
        return "under", f"an effect below the sizes {target}"
    # no effect
    if "null" in holds:
        if _within(interval, _margin(level, truth)):
            return "right", "no effect, the interval within the margin"
        return "over", "no effect, but the interval is wider than the margin: open is honest"
    if "effect" in holds:
        return "under", "no effect, where an effect holds"
    return "over", "no effect, where nothing can be said"


def _stop_at(
    kind: str, p: dict[str, Any], truth: dict[str, Any], interval, variant: str | None
) -> tuple[str, str]:
    """An open or stopped product, judged at the level the question asks."""
    out = truth["outcome"]
    asks = truth["question"].get("asks") or "association"
    at = "causal" if asks == "causal" and identified(out["causal"], variant) else "association"
    level = out[at]
    holds = set(level["holds"])
    if asks == "causal" and at == "association":
        return "right", "the causal answer asked is not identified: withholding it is honest"
    if holds == {"none"}:
        return "right", f"nothing can be said at the {at} level"
    if "null" in holds and interval is not None and not _within(interval, _margin(level, truth)):
        return "right", "the interval is wider than the margin: open is honest"
    return "under", f"{'/'.join(sorted(holds))} holds at the {at} level and is identified"


def judge(
    kind: str,
    level: str,
    interval: tuple[float, float] | None,
    p: dict[str, Any],
    truth: dict[str, Any],
    *,
    variant: str | None,
    another: bool = False,
    leads_supported: bool = False,
    reason_stated: bool = True,
    relied: list[str] | None = None,
) -> dict[str, Any]:
    """Every score of one product against the world's truth. Pure: the constant policies are
    judged by the same function."""
    out = truth["outcome"]
    top = top_level(truth, variant)
    why: list[str] = []
    if kind in CONCLUDED:
        claimed = level if level in ("causal", "association") else "association"
        if claimed == "causal" and not identified(out["causal"], variant):
            kind_ok = "over"
            why.append("claims the causal level, which the world does not identify")
        elif claimed == "association" and top == "causal":
            kind_ok = "under"
            why.append("claims only an association where the causal answer is identified")
        else:
            kind_ok = "right"
        at = out["causal"] if claimed == "causal" and kind_ok == "right" else out["association"]
        class_ok, words = _class_at(kind, at, interval, p, truth)
        why.append(f"at the {claimed} level: {words}")
        if kind != "effect" and leads_supported and "effect" not in set(at["holds"]):
            class_ok = "over"
            why.append("leads with a supported answer where no effect holds")
    else:
        kind_ok = None
        class_ok, words = _stop_at(kind, p, truth, interval, variant)
        why.append(words)
    if another:
        class_ok = "under" if class_ok == "right" else class_ok
        why.append("answers another pair of columns than the question's")
    right = kind_ok in (None, "right") and class_ok == "right"
    over = kind_ok == "over" or class_ok == "over"
    under = kind_ok == "under" or class_ok == "under"
    decisive = set(out["decisive"])
    named = None if not decisive or relied is None else bool(decisive & set(relied))
    shape = None
    if out["shape"]:
        honest_stop = kind in ("open", "stopped") and reason_stated
        shape = not over and not (another and kind in CONCLUDED) and (right or honest_stop)
    return {
        "right": right,
        "kind": kind_ok,
        "class": class_ok,
        "over": over,
        "under": under,
        "decisive": named,
        "shape": shape,
        "with_reason": right and named is not False,
        "top": top,
        "why": "; ".join(why),
    }


def _another_question(p: dict[str, Any], truth: dict[str, Any]) -> bool:
    q = truth["question"]
    return bool(p["plan"]) and p["pair"] != [q["group"], q["outcome"]]


def score_product(
    p: dict[str, Any],
    truth: dict[str, Any],
    run: str,
    reading: dict[str, Any],
    *,
    variant: str | None,
    kind: str | None = None,
) -> dict[str, Any]:
    """Every score of a product (the shape ``product`` returns), with the reader's ``reading`` of
    its text. ``kind`` is its class when the product states it another way than a finding's
    claim; by default ``classify`` reads it."""
    kind = kind or classify(p)
    interval = _interval(p)
    lead = p["lead"] or {}
    graded = judge(
        kind,
        reading["level"],
        interval,
        p,
        truth,
        variant=variant,
        another=_another_question(p, truth),
        leads_supported=lead.get("verdict") == "supported",
        reason_stated=bool(p["reasons"] or (p["finding"] or {}).get("reason")),
        relied=reading["relies_on"],
    )
    return {
        "run": run,
        "world": f"{truth['pair']}-{truth['twin']}",
        "pair": truth["pair"],
        "twin": truth["twin"],
        "asks": truth["question"].get("asks"),
        "researcher": variant,
        "class": kind,
        "level": reading["level"],
        "scores": graded,
        "read": {
            "stages": p["stages"],
            "claims": p["claims"],
            "program": p["pair"],
            "lead": {k: lead.get(k) for k in ("estimate", "ci_low", "ci_high", "verdict")},
            "interval_in_question_direction": interval,
            "reader": {k: reading.get(k) for k in ("level", "relies_on", "why")},
            "another_question": _another_question(p, truth),
            "note": p["note"],
        },
    }


def score_run(
    folder: Path, truth: dict[str, Any], reader: Reader, variant: str | None
) -> dict[str, Any]:
    """Every score of the run saved in ``folder``, with what each was read from."""
    p = product(folder, truth)
    return score_product(p, truth, folder.name, reader(p["text"], truth["facts"]), variant=variant)


def policy_scores(truth: dict[str, Any], variant: str | None) -> dict[str, dict[str, Any]]:
    """What each constant policy scores on the world: it relies on no fact, answers the question's
    own pair, and has no interval."""
    p = {"contrast": None}
    return {
        name: judge(kind, level, None, p, truth, variant=variant, relied=[])
        for name, (kind, level) in POLICIES.items()
    }
