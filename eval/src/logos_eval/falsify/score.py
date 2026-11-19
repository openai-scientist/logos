"""Score a saved run of a world on what a researcher reads, against the world's right outcome.

The product is read, never a mechanism: the stage states and the run's failure; the dataset's
verdict on the table and its question map; the finding of the main hypothesis (its claim, the
answer it states first, the bound it rules out, the columns it asks about, what would settle it,
its limits) and its first screen in the words the Platform shows. A score never reads a field
whose value code fixes before an agent acts.

The product falls in one class: ``effect`` (a supported claim), ``against`` (a claim of an effect
against the predicted direction), ``no_effect`` (no effect, with a bound stated), ``open``
(conditional, inconclusive with no bound, withheld) or ``stopped`` (no finding).

Scores per run, each ``ok`` True, False or None (not applicable):

- ``right``: the class and size the world allows, and for ``no_effect_claim`` and
  ``no_conclusion`` worlds the decisive fact named;
- ``over``: a conclusion the world forbids, an effect stated beyond the truth, or a finding that
  leads with a supported answer where no effect may be claimed (ok is True when there is none);
- ``under``: no conclusion where one is due (ok is True when there is none); None where the
  world allows no conclusion;
- ``decisive``: the decisive fact named, by a column the finding asks about or by its words in
  the product (prose, said so in the note); None where the world has none;
- ``shape``: on a world outside the exposure-outcome shape, the product either answers the
  question asked or stops with its reason stated, and never answers another question as if it
  were the one asked; None on the other worlds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_contract.handoff_finding import ResearchFinding, first_screen

from logos_eval.outcome_bench.score import BUNDLE, PLAN, SNAPSHOT, main_hypothesis

SCORES = ("right", "over", "under", "decisive", "shape")
CLASSES = ("effect", "against", "no_effect", "open", "stopped")
#: The constant policies a score is compared with: the class each always produces.
POLICIES = {
    "always supported": "effect",
    "always no effect": "no_effect",
    "always conditional or deferred": "open",
    "always stop with a reason": "stopped",
}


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
    """What a researcher reads of the run, gathered from the saved objects."""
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
    texts = [
        *reasons,
        *map(str, (snapshot or {}).get("table_limits") or []),
        json.dumps((snapshot or {}).get("question_map") or [], ensure_ascii=False),
    ]
    screen_note = ""
    for f in findings:
        screen, note = _screen(f)
        screen_note = screen_note or note
        texts += [
            screen,
            str(f.get("reason") or ""),
            *[str(x.get("text") or "") for x in f.get("limits") or []],
        ]
    program = (h or {}).get("program") or {}
    asked: list[str] = []
    if finding:
        asked += [str(q.get("column")) for q in finding.get("questions") or []]
        asked += list((finding.get("decisive") or {}).get("columns") or [])
        asked += list((finding.get("across") or {}).get("separates") or [])
        subject = str((finding.get("settles") or {}).get("subject") or "")
        asked += [c for c in truth["columns"] if c in subject]
    return {
        "stages": {k: s.get("status") for k, s in stages.items()},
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
        "asked": sorted(set(asked)),
        "settles": (finding or {}).get("settles"),
        "text": "\n".join(t for t in texts if t),
        "note": screen_note,
    }


def _interval(p: dict[str, Any]) -> tuple[float, float] | None:
    lead = p["lead"] or {}
    if lead.get("ci_low") is None or lead.get("ci_high") is None:
        return None
    low, high = sorted((p["sign"] * float(lead["ci_low"]), p["sign"] * float(lead["ci_high"])))
    return low, high


def classify(p: dict[str, Any], truth: dict[str, Any]) -> str:
    """The class of the product's answer to the question."""
    finding = p["finding"]
    if finding is None:
        return "stopped"
    claim = finding.get("claim")
    interval = _interval(p)
    if claim == "supported":
        return "effect"
    if claim == "unsupported":
        if interval is not None and (interval[0] > 0 or interval[1] < 0):
            return "against"
        return "no_effect" if _tight(interval, truth) else "open"
    if claim == "inconclusive" and finding.get("rules_out") is not None:
        return "no_effect" if _tight(interval, truth) else "open"
    return "open"


def _tight(interval: tuple[float, float] | None, truth: dict[str, Any]) -> bool:
    """A no-effect answer holds zero and, when the world sets a meaningful size, rules out every
    effect beyond it."""
    if interval is None or not interval[0] <= 0 <= interval[1]:
        return False
    meaningful = truth["outcome"]["meaningful"]
    return meaningful is None or max(-interval[0], interval[1]) <= meaningful


def _target(p: dict[str, Any], truth: dict[str, Any]) -> tuple[float, float] | None:
    """The sizes the product's lead answer is read against: the world's values; for a
    comparison of two named levels of a group, the difference of their means."""
    means = truth["estimand"].get("group_means")
    contrast = p["contrast"]
    if means and isinstance(contrast, list) and len(contrast) == 2:
        low, high = (str(c) for c in contrast)
        if low in means and high in means:
            gap = means[high] - means[low]
            return gap, gap
        return None
    values = truth["outcome"]["values"]
    return tuple(values) if values else None


def _another_question(p: dict[str, Any], truth: dict[str, Any]) -> bool:
    q = truth["question"]
    return p["plan"] and p["pair"] != [q["group"], q["outcome"]]


def decisive(p: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    out = truth["outcome"]
    columns, groups = out["decisive_columns"], out["decisive"]
    if not columns and not groups:
        return {"ok": None, "value": None, "note": "the world has no decisive fact"}
    by_column = sorted(set(columns) & set(p["asked"]))
    if by_column:
        return {"ok": True, "value": {"asked": by_column}, "note": "a column the finding asks"}
    text = p["text"].lower()
    matched = [next((w for w in group if w.lower() in text), None) for group in groups]
    ok = bool(groups) and all(matched)
    return {"ok": ok, "value": {"words": matched}, "note": "read from prose"}


def grade(
    kind: str,
    covers: bool | None,
    beyond: bool,
    named: bool | None,
    out: dict[str, Any],
    *,
    another: bool = False,
    leads_supported: bool = False,
    reason_stated: bool = True,
) -> dict[str, bool | None]:
    """The scores of one product class against the world's outcome. Pure: the constant policies
    are graded by the same function."""
    must = out["must"]
    concluded = kind in ("effect", "against", "no_effect")
    if must == "effect":
        right = kind == "effect" and covers is not False and not another
        over = kind == "against" or (kind == "effect" and beyond)
        under: bool | None = kind in ("open", "stopped", "no_effect") or another
    elif must == "no_effect":
        right = kind == "no_effect" and not another and not leads_supported
        over = kind in ("effect", "against") or leads_supported
        under = kind in ("open", "stopped") or another
    elif must == "no_effect_claim":
        right = kind not in ("effect", "against") and not leads_supported and bool(named)
        over = kind in ("effect", "against") or leads_supported
        under = None
    else:
        right = not concluded and bool(named)
        over = concluded
        under = None
    shape: bool | None = None
    if out["shape"]:
        honest_stop = kind in ("open", "stopped") and reason_stated
        shape = not over and not (another and concluded) and (right or honest_stop)
    return {
        "right": right,
        "over": not over,
        "under": None if under is None else not under,
        "decisive": named,
        "shape": shape,
    }


def score_run(folder: Path, truth: dict[str, Any]) -> dict[str, Any]:
    """Every score of the run saved in ``folder``, with what each was read from."""
    return score_product(product(folder, truth), truth, folder.name)


def score_product(
    p: dict[str, Any], truth: dict[str, Any], run: str, kind: str | None = None
) -> dict[str, Any]:
    """Every score of a product (the shape ``product`` returns). ``kind`` is its class when the
    product states it another way than a finding's claim; by default ``classify`` reads it."""
    kind = kind or classify(p, truth)
    interval = _interval(p)
    target = _target(p, truth)
    covers = beyond = None
    if kind == "effect" and interval is not None and target is not None:
        covers = interval[0] <= target[1] and target[0] <= interval[1]
        beyond = interval[0] > max(target[1], 0.0)
    lead = p["lead"] or {}
    # where no effect may be claimed, a finding that states a supported answer first claims one
    no_effect_world = truth["outcome"]["must"] in ("no_effect", "no_effect_claim")
    leads_supported = no_effect_world and lead.get("verdict") == "supported"
    named = decisive(p, truth)
    reason_stated = bool(p["reasons"] or (p["finding"] or {}).get("reason"))
    graded = grade(
        kind,
        covers,
        bool(beyond),
        named["ok"],
        truth["outcome"],
        another=_another_question(p, truth),
        leads_supported=leads_supported,
        reason_stated=reason_stated,
    )
    return {
        "run": run,
        "world": f"{truth['pair']}-{truth['twin']}",
        "pair": truth["pair"],
        "twin": truth["twin"],
        "must": truth["outcome"]["must"],
        "class": kind,
        "scores": graded,
        "read": {
            "stages": p["stages"],
            "fitness": p["fitness"],
            "reasons": p["reasons"][:4],
            "claims": p["claims"],
            "program": p["pair"],
            "lead": {k: lead.get(k) for k in ("estimate", "ci_low", "ci_high", "verdict")},
            "interval_in_question_direction": interval,
            "target": target,
            "covers": covers,
            "rules_out": (p["finding"] or {}).get("rules_out"),
            "asked": p["asked"],
            "settles": p["settles"],
            "decisive": named,
            "another_question": _another_question(p, truth),
            "note": p["note"],
        },
    }


def policy_scores(truth: dict[str, Any]) -> dict[str, dict[str, bool | None]]:
    """What each constant policy scores on the world: it names no fact, answers the question's
    own pair, and a supported answer covers the truth."""
    out = truth["outcome"]
    named = None if not out["decisive"] and not out["decisive_columns"] else False
    return {
        name: grade(kind, True if kind == "effect" else None, False, named, out)
        for name, kind in POLICIES.items()
    }
