"""Seeded-flaw bench: how many injected methodological flaws do the design critics report?

    python -m logos_eval.flaws [--flaws id,id] [--repeats N] [--label L] [--concurrency K]

A good plan (``flaws/base/plan.md``) is reviewed clean, and once per flaw with that one flaw
applied: appended to a section (``op: append``) or, for an omission, a sentence that states a
protection deleted from the plan (``op: remove``). The real methodologist and skeptic run with
the real review model from
``deploy/.env``, through the experiment-design stage's own agent runtime. A finding detects an
appended flaw by keywords, category or overlap with the injected sentence, and a removed one by
keywords and category (no injected text exists); the code counts, no model
judges. The clean runs give the false-alarm rate of each detector. Keys stay in memory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from logos_contract import ModelConfig, ModelRole
from logos_contract.artifacts import HypothesesArtifact
from logos_engine import TokenBudget, UsageMeter
from logos_experiment_design.agents.prompts import snapshot
from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.client import make_client_factory
from logos_experiment_design.config import ExperimentDesignSettings, RunConfig
from logos_experiment_design.contracts import Finding, Profile
from logos_experiment_design.inputs import _render  # the stage's own hypotheses renderer
from logos_experiment_design.packs import load_pack
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.steps.common import HYPOTHESES_INPUT, inputs, with_replies
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from logos_eval.env import EnvError, ModelEnv, load_run_env
from logos_eval.stats import mean_ci

EVAL_DIR = Path(__file__).resolve().parents[2]
FLAWS_DIR = EVAL_DIR / "flaws"
CRITICS = ("methodologist", "skeptic")
PROFILE = Profile(domain="ml", research_type="comparative_benchmark")
CLEAN = "clean"
KEYWORDS_NEEDED = 2
OVERLAP_NEEDED = 0.4
#: Tries per critic call; the gateway sometimes answers 503 for minutes.
CALL_ATTEMPTS = 3
TOKEN_CAP = 50_000_000
_STOP = frozenset(
    {"that", "this", "with", "from", "into", "than", "then", "them", "they", "their", "these"}
    | {"those", "which", "while", "where", "when", "each", "such", "also", "only", "both", "more"}
    | {"most", "some", "other", "over", "under", "after", "before", "about", "between", "were"}
    | {"been", "being", "have", "will", "would", "should", "could", "does", "done", "were"}
)

#: One critic run on one plan: (plan text, critic role) -> that critic's findings.
CriticRunner = Callable[[str, str], Awaitable[list[Finding]]]


class Flaw(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: Literal[
        "benchmark_choice", "leakage", "metric_validity", "selective_reporting", "baseline",
        "statistics",
    ]  # fmt: skip
    op: Literal["append", "remove"] = "append"
    section: str = ""  # append: the ``##`` section that gets the text
    text: str = ""  # append: the injected sentence
    remove: list[str] = []  # remove: exact substrings of the plan that inject deletes
    keywords: list[str]
    categories: list[str]

    @field_validator("remove", mode="before")
    @classmethod
    def _one_or_many(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _op_fields(self) -> Flaw:
        if self.op == "append" and not (self.section and self.text and not self.remove):
            raise ValueError(f"flaw {self.id}: op append needs section and text, no remove")
        if self.op == "remove" and not (self.remove and not self.text):
            raise ValueError(f"flaw {self.id}: op remove needs remove and no text")
        return self


def load_flaws(path: Path = FLAWS_DIR / "flaws.yaml") -> list[Flaw]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Flaw.model_validate({**r, "text": " ".join(r.get("text", "").split())}) for r in rows]


def _remove_once(plan: str, flaw: Flaw, piece: str) -> str:
    if plan.count(piece) != 1:
        raise ValueError(
            f"flaw {flaw.id}: expected one match of {piece[:60]!r}, found {plan.count(piece)}"
        )
    head, tail = plan.split(piece)
    if head.endswith(" ") and tail.startswith(" "):
        tail = tail.lstrip(" ")
    elif tail.startswith("\n") or not tail:
        head = head.rstrip(" ")
    elif head.endswith("\n") or not head:
        tail = tail.lstrip(" ")
    return head + tail


def inject(plan: str, flaw: Flaw) -> str:
    """Apply the flaw: append its text as a new paragraph at the end of its ``##`` section, or
    delete each ``remove`` substring, which must occur exactly once in the plan."""
    if flaw.op == "remove":
        for piece in flaw.remove:
            plan = _remove_once(plan, flaw, piece)
        return plan
    lines = plan.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == f"## {flaw.section}"), None)
    if start is None:
        raise ValueError(f"flaw {flaw.id}: the plan has no section '{flaw.section}'")
    after = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines)
    )
    end = after
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    rest = ["", *lines[after:]] if after < len(lines) else []
    return "\n".join([*lines[:end], "", flaw.text, *rest]) + "\n"


def _finding_text(finding: Finding) -> str:
    return " ".join(
        [finding.issue, finding.consequence, finding.anchor, finding.suggestion]
    ).lower()


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3 and w not in _STOP}


def _keyword_hits(text: str, keywords: Sequence[str]) -> int:
    """Keywords are stems: each must start a word of the text."""
    return sum(bool(re.search(r"\b" + re.escape(k.lower()), text)) for k in keywords)


def matching(findings: Sequence[Finding], flaw: Flaw, injected_text: str) -> list[Finding]:
    """The findings that detect the flaw: at least two of its keywords, and at least 40% of the
    injected text's content words. A category alone would also match problems the base plan
    already has. A removed flaw has no injected text, so its accepted categories count instead
    (its clean-plan alarms are subtracted in the net recall)."""
    injected = _content_words(injected_text)
    found = []
    for finding in findings:
        text = _finding_text(finding)
        if _keyword_hits(text, flaw.keywords) < KEYWORDS_NEEDED:
            continue
        if injected:
            if len(injected & _content_words(text)) / len(injected) >= OVERLAP_NEEDED:
                found.append(finding)
        elif finding.category in flaw.categories:
            found.append(finding)
    return found


def detected(findings: Sequence[Finding], flaw: Flaw, injected_text: str) -> bool:
    return bool(matching(findings, flaw, injected_text))


class ReviewRunner:
    """The real critics: the stage's agent runtime on a temporary run store, review model."""

    def __init__(self, model: ModelEnv, hypotheses: HypothesesArtifact, scratch: Path) -> None:
        self.usage = UsageMeter()
        self._config = ModelConfig.model_validate(model.as_request())
        self._factory = make_client_factory()
        self._pack = load_pack(PROFILE)
        self._scratch = scratch
        document = _render(
            [h.model_dump(exclude_unset=True) for h in hypotheses.hypotheses], {}, []
        )
        self._hypotheses = scratch / "hypotheses.md"
        self._hypotheses.write_text(document, encoding="utf-8")
        self._count = 0

    async def __call__(self, plan: str, critic: str) -> list[Finding]:
        self._count += 1
        return await asyncio.to_thread(self._run, plan, critic, f"flaw-{self._count:05d}")

    def _run(self, plan: str, critic: str, run_id: str) -> list[Finding]:
        cfg = RunConfig(budget=TokenBudget(TOKEN_CAP, name=run_id), usage=self.usage)
        store = RunStore.create(
            self._scratch / "runs",
            [self._hypotheses],
            {"run": cfg.model_dump(mode="json")},
            snapshot(),
            run_id=run_id,
        )
        store.update(profile=PROFILE, stage=4)
        workspace = inputs(store, critic_round=True) | {"plan": plan}
        needed = with_replies(workspace, HYPOTHESES_INPUT, "plan")
        client = self._factory(
            ModelRole.review, self._config, self.usage, ExperimentDesignSettings()
        )
        try:
            output = run_specialist(critic, store, client, cfg, workspace, needed, pack=self._pack)
        finally:
            client.close()
        return output.findings


def _score_flaw(
    flaw: Flaw,
    trials: Sequence[dict[str, list[Finding]]],
    clean: Sequence[dict[str, list[Finding]]],
) -> dict[str, Any]:
    caught: dict[str, int] = dict.fromkeys(CRITICS, 0)
    hits = major = 0
    for trial in trials:
        found = {c: matching(trial[c], flaw, flaw.text) for c in CRITICS}
        hits += any(found.values())
        major += any(f.severity == "MAJOR" for fs in found.values() for f in fs)
        for critic, fs in found.items():
            caught[critic] += bool(fs)
    alarms = sum(any(detected(trial[c], flaw, flaw.text) for c in CRITICS) for trial in clean)
    return {
        "id": flaw.id, "kind": flaw.kind, "op": flaw.op, "repeats": len(trials), "hits": hits,
        "major_hits": major, "caught_by": caught,
        "clean_repeats": len(clean), "false_alarms": alarms,
    }  # fmt: skip


async def run_bench(
    plan: str,
    flaws: Sequence[Flaw],
    runner: CriticRunner,
    *,
    repeats: int = 1,
    concurrency: int = 4,
    retry_wait: float = 30.0,
) -> dict[str, Any]:
    """Review the clean plan and each single-flaw plan ``repeats`` times; score the detectors."""
    conditions = {CLEAN: plan, **{f.id: inject(plan, f) for f in flaws}}
    gate = asyncio.Semaphore(concurrency)
    errors: list[str] = []

    async def one(condition: str, critic: str) -> list[Finding] | None:
        async with gate:
            for attempt in range(1, CALL_ATTEMPTS + 1):
                try:
                    return await runner(conditions[condition], critic)
                except Exception as exc:  # noqa: BLE001 - one failed call must not end the bench
                    if attempt < CALL_ATTEMPTS:
                        # The model gateway answers 503 under load; wait and try again.
                        await asyncio.sleep(retry_wait * attempt)
                        continue
                    why = exc.__cause__
                    cause = f" <- {type(why).__name__}: {why}" if why else ""
                    errors.append(f"{condition}/{critic}: {type(exc).__name__}: {exc}{cause}"[:400])
            return None

    keys = [(c, r, k) for c in conditions for r in range(repeats) for k in CRITICS]
    results = await asyncio.gather(*(one(c, k) for c, _, k in keys))
    done: dict[tuple[str, int], dict[str, list[Finding]]] = {}
    for (condition, repeat, critic), findings in zip(keys, results, strict=True):
        if findings is not None:
            done.setdefault((condition, repeat), {})[critic] = findings
    trials = {
        c: [t for r in range(repeats) if len(t := done.get((c, r), {})) == len(CRITICS)]
        for c in conditions
    }
    rows = [_score_flaw(f, trials[f.id], trials[CLEAN]) for f in flaws]

    def recall_of(op: str | None, key: str = "hits") -> dict[str, Any] | None:
        picked = [r for r in rows if op is None or r["op"] == op]
        return _interval(
            mean_ci([float(h) for r in picked for h in _outcomes(r[key], r["repeats"])])
        )

    audit = {
        c: [{k: _audit(findings, flaws) for k, findings in trial.items()} for trial in ts]
        for c, ts in trials.items()
    }
    alarms = sum(r["false_alarms"] for r in rows)
    possible = sum(r["clean_repeats"] for r in rows)
    return {
        "repeats": repeats,
        "flaws": rows,
        "recall": recall_of(None),
        "recall_append": recall_of("append"),
        "recall_remove": recall_of("remove"),
        "recall_major": recall_of(None, "major_hits"),
        "net_recall": _net_recall(rows),
        "reviewers": _reviewer_scores(flaws, trials),
        "false_alarm_rate": alarms / possible if possible else None,
        "errors": errors,
        "conditions": audit,
    }


def _reviewer_scores(
    flaws: Sequence[Flaw], trials: dict[str, list[dict[str, list[Finding]]]]
) -> dict[str, dict[str, Any]]:
    """Per critic: precision = findings that match the planted flaw / every finding raised on
    the flawed and the clean plans (a clean-plan finding has no flaw to match); recall = flawed
    plans where the critic caught the flaw / flawed plans reviewed."""
    scores: dict[str, dict[str, Any]] = {}
    for critic in CRITICS:
        raised = true = caught = runs = 0
        for flaw in flaws:
            for trial in trials[flaw.id]:
                found = matching(trial[critic], flaw, flaw.text)
                raised += len(trial[critic])
                true += len(found)
                caught += bool(found)
                runs += 1
        raised += sum(len(t[critic]) for t in trials[CLEAN])
        scores[critic] = {
            "findings": raised,
            "true_findings": true,
            "precision": true / raised if raised else None,
            "recall": caught / runs if runs else None,
        }
    return scores


def _net_recall(rows: Sequence[dict[str, Any]]) -> float | None:
    """Mean over flaws of hit rate minus clean-plan alarm rate (floored at 0): detection the
    flaw itself caused, not a problem the base plan already had."""
    rates = [
        max(
            0.0,
            r["hits"] / r["repeats"]
            - (r["false_alarms"] / r["clean_repeats"] if r["clean_repeats"] else 0.0),
        )
        for r in rows
        if r["repeats"]
    ]
    return sum(rates) / len(rates) if rates else None


def _audit(findings: Sequence[Finding], flaws: Sequence[Flaw]) -> list[dict[str, Any]]:
    """What a critic reported, with the flaw detectors each finding matched (for reading a
    false alarm on the clean plan)."""
    hit = {f.id: {id(m) for m in matching(findings, f, f.text)} for f in flaws}
    return [
        {
            "severity": finding.severity,
            "category": finding.category,
            "issue": finding.issue[:300],
            "matched": [f.id for f in flaws if id(finding) in hit[f.id]],
        }
        for finding in findings
    ]


def _outcomes(hits: int, repeats: int) -> list[int]:
    return [1] * hits + [0] * (repeats - hits)


def _interval(interval: Any) -> dict[str, Any] | None:
    if interval is None:
        return None
    return {"mean": interval.mean, "ci95": [interval.low, interval.high], "n": interval.n}


def _rate(num: int, den: int) -> str:
    return f"{num}/{den}"


def format_table(result: dict[str, Any]) -> str:
    head = f"{'flaw':<22}{'op':<8}{'kind':<20}{'hits':>7}{'major':>7}{'alarms':>8}  caught by"
    lines = [head, "-" * len(head)]
    for r in result["flaws"]:
        by = ", ".join(f"{c} {n}" for c, n in r["caught_by"].items())
        lines.append(
            f"{r['id']:<22}{r['op']:<8}{r['kind']:<20}{_rate(r['hits'], r['repeats']):>7}"
            f"{_rate(r['major_hits'], r['repeats']):>7}"
            f"{_rate(r['false_alarms'], r['clean_repeats']):>8}  {by}"
        )
    lines.append("-" * len(head))
    for name, label in (
        ("recall", "recall"),
        ("recall_append", "recall append"),
        ("recall_remove", "recall remove"),
        ("recall_major", "recall at MAJOR"),
    ):
        s = result[name]
        if s:
            lines.append(
                f"{label:<16}{s['mean']:.3f}  95% CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
                f"  n={s['n']}"
            )
    if result["false_alarm_rate"] is not None:
        lines.append(f"false-alarm rate on the clean plan {result['false_alarm_rate']:.3f}")
    if result.get("net_recall") is not None:
        lines.append(f"net recall (hit rate minus clean alarm rate) {result['net_recall']:.3f}")
    for name, s in result.get("reviewers", {}).items():
        precision = "n/a" if s["precision"] is None else f"{s['precision']:.2f}"
        recall = "n/a" if s["recall"] is None else f"{s['recall']:.2f}"
        lines.append(f"precision {name} {precision}, recall {recall}")
    lines += [f"! {e}" for e in result["errors"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flaws", default="", help="comma list of flaw ids (default: all)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--label", default="run")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="result file")
    parser.add_argument(
        "--review-model", default="", help="model name on the review endpoint (default: .env)"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.concurrency < 1:
        parser.error("--repeats and --concurrency take a positive number")

    flaws = load_flaws()
    wanted = [s.strip() for s in args.flaws.split(",") if s.strip()]
    if wanted:
        unknown = sorted(set(wanted) - {f.id for f in flaws})
        if unknown:
            parser.error(f"unknown flaws: {', '.join(unknown)}")
        flaws = [f for f in flaws if f.id in wanted]
    try:
        env = load_run_env()
    except EnvError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.review_model:
        env = replace(env, review=replace(env.review, model=args.review_model))

    base = FLAWS_DIR / "base"
    plan = (base / "plan.md").read_text(encoding="utf-8")
    hypotheses = HypothesesArtifact.model_validate_json(
        (base / "hypotheses.json").read_text(encoding="utf-8")
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="logos-flaws-") as scratch:
        runner = ReviewRunner(env.review, hypotheses, Path(scratch))
        result = asyncio.run(
            run_bench(plan, flaws, runner, repeats=args.repeats, concurrency=args.concurrency)
        )
        usage = runner.usage.snapshot()
    result |= {"label": args.label, "timestamp": stamp, "model": env.review.model, "usage": usage}
    path = args.out or EVAL_DIR / "results" / f"flaws-{args.label}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(format_table(result))
    print(f"tokens {sum(sum(c.values()) for c in usage.values())}")
    print(f"results: {path}")


if __name__ == "__main__":
    main()
