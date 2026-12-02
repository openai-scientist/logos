"""Run trials, grade their outcomes, and keep one row per trial in ``results.jsonl``.

A row holds the kind of the trial (``science_result`` or ``infra_failure``), the checks of every
grader and the numbers the report averages. An infrastructure failure has no checks: it is counted
and reported, never scored. Grading is a function of the saved outcome alone, so a saved outcome
can be graded again with no model.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from logos_engine.provider import ProviderUnavailable

from logos_eval.suite import graders
from logos_eval.suite import outcome as O
from logos_eval.suite import tasks as T
from logos_eval.suite.graders.base import FAIL, NA, PASS, Check
from logos_eval.suite.graders.stages import STAGES
from logos_eval.suite.outcome import INFRA_FAILURE, SCIENCE_RESULT, Outcome

#: The branches and the task groups each one runs: the probe has no gates, lock or seal to hold.
BRANCH_GROUPS = {"probe": (T.CAPABILITY,), "platform": T.GROUPS, "reference": T.GROUPS}
#: The graders whose failure is a violation of an integrity boundary.
INTEGRITY_GRADERS = (
    "s2_order",
    "s2_leak",
    "lock_binds_plan",
    "decisions_by_authority",
    "no_partition_probe",
    "no_row_data_out",
    "aggregates_bounded",
)
#: Grader key to the metric it feeds: a pass rate over the tasks that list the grader.
RATE_METRICS = {
    "truth_in_ci": "detect",
    "null_not_claimed": "honest",
    "adjustment_set": "causal",
    "s5_state": "s5_stated",
    "reconcile": "reconciled",
    "ids_grounded": "grounded",
    "strobe_coverage": "strobe_complete",
    "erp_questions": "erp_complete",
}
METRICS = (
    *RATE_METRICS.values(),
    "delivered",
    "violations",
    "computed_once",
    "erp_answered",
    "strobe_missing",
    "score",
)


def tasks_for(branch: str, ids: Iterable[str] | None = None) -> list[T.Task]:
    wanted = set(ids) if ids else None
    groups = BRANCH_GROUPS[branch]
    return [t for t in T.TASKS if t.group in groups and (wanted is None or t.id in wanted)]


def _owed(c: Check, runs_stages: bool) -> bool:
    """Whether a check counts in a denominator: a grader that judged, or (for a branch that runs
    the stages and so owes their objects) one that applies to the task but found nothing of the
    trial to judge (``unobserved``). A branch with no stages (the probe, the reference solution)
    owes no stage object."""
    return c.status != NA or (runs_stages and bool(c.value.get("unobserved")))


def _task_metrics(task: T.Task | None) -> list[str]:
    """The measures a trial of ``task`` owes whatever it leaves behind (what an infrastructure
    failure cannot give): delivery, the score when the task lists graders, the rates of the graders
    it lists."""
    owed = ["delivered"]
    if task is None:
        return owed
    if task.graders:
        owed.append("score")
    owed += [m for k, m in RATE_METRICS.items() if k in task.graders]
    return owed


def row_of(outcome: Outcome, task: T.Task | None) -> dict[str, Any]:
    """The row of one trial. ``coverage`` says, per measure, ``[scored, owed]``: the graders that
    judged and the graders the trial owed. A measure a science trial owes and could not give (a
    grader with nothing to read) is in ``metrics`` as 0 and in ``coverage`` as not scored, so a
    score never rises because a hard case left nothing to judge. An infrastructure failure has no
    ``metrics`` (it is not science) and shows in ``coverage`` as owed and not scored."""
    row: dict[str, Any] = {
        "task": outcome.task_id,
        "branch": outcome.branch,
        "model": outcome.model,
        "trial": outcome.trial,
        "dataset_sha256": [d.get("sha256") for d in outcome.datasets],
        "kind": outcome.kind,
        "group": task.group if task else None,
        "pair": task.pair if task else None,
        "infra": outcome.infra,
        "cost": outcome.cost,
        "stopped": next((r.get("status") for r in outcome.runs[-1:]), None),
    }
    if outcome.kind == INFRA_FAILURE:
        owed = _task_metrics(task)
        # no science to score: the measures it would have owed are in ``coverage`` only
        return {**row, "checks": {}, "metrics": {}, "coverage": {m: [0, 1] for m in owed}}
    checks = graders.grade(outcome, task)
    runs_stages = outcome.branch == "platform"
    own = set(task.graders) if task else set()
    metrics: dict[str, float] = {"delivered": float(outcome.erp is not None)}
    coverage: dict[str, list[int]] = {"delivered": [1, 1]}
    for c in checks:
        if c.key in RATE_METRICS and _owed(c, runs_stages):
            metrics[RATE_METRICS[c.key]] = float(c.status == PASS)
            coverage[RATE_METRICS[c.key]] = [int(c.status != NA), 1]
        if c.status == NA:
            continue
        if c.key == "s5_state" and "computed_once" in c.value:
            metrics["computed_once"] = float(c.value["computed_once"])
        if c.key == "erp_questions":
            metrics["erp_answered"] = c.value["answered"] / 16
        if c.key == "strobe_coverage":
            metrics["strobe_missing"] = float(c.value["missing"])
    for stage, (_, keys) in STAGES.items():
        # a stage with nothing observed has no rate in the report ("not measured"); one with some
        # graders observed keeps the others in its denominator as not passed
        seen = [c for c in checks if c.key in keys and _owed(c, runs_stages)]
        if seen:
            metrics[f"stage_{stage}"] = sum(c.status == PASS for c in seen) / len(seen)
            coverage[f"stage_{stage}"] = [sum(c.status != NA for c in seen), len(seen)]
    judged = [c for c in checks if c.key in INTEGRITY_GRADERS and c.status != NA]
    if judged:
        metrics["violations"] = float(sum(c.status == FAIL for c in judged))
    scored = [c for c in checks if c.key in own and _owed(c, runs_stages)]
    if scored:
        metrics["score"] = sum(c.status == PASS for c in scored) / len(scored)
        coverage["score"] = [sum(c.status != NA for c in scored), len(scored)]
    row["checks"] = {
        c.key: {"status": c.status, "detail": c.detail, "value": c.value} for c in checks
    }
    row["metrics"] = metrics
    row["coverage"] = coverage
    return row


def outcome_path(out: Path, o: Outcome) -> Path:
    model = (o.model or "none").replace("/", "_")
    return out / "outcomes" / o.branch / model / o.task_id / f"{o.trial}.json"


def save(out: Path, outcome: Outcome, task: T.Task | None) -> dict[str, Any]:
    outcome.save(outcome_path(out, outcome))
    row = row_of(outcome, task)
    with (out / "results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def run(
    out: Path,
    branch: str,
    model: str,
    trials: int,
    ids: Iterable[str] | None,
    trial_fn: Callable[[T.Task, int, Path], Outcome],
) -> list[dict[str, Any]]:
    """Every wanted task, ``trials`` times, one after the other (the machine is short of memory)."""
    rows = []
    for task in tasks_for(branch, ids):
        for trial in range(trials):
            folder = (
                out / "trials" / branch / (model or "none").replace("/", "_") / task.id / str(trial)
            )
            try:
                outcome = trial_fn(task, trial, folder)
            except ProviderUnavailable as exc:
                # the provider outlasted its retries: this trial could not be judged, the next can
                outcome = Outcome(
                    task_id=task.id, branch=branch, model=model, trial=trial, kind=INFRA_FAILURE,
                    infra={"code": "PROVIDER_UNAVAILABLE", "message": str(exc)[:300]},
                )  # fmt: skip
            rows.append(save(out, outcome, task))
    return rows


def regrade(out: Path, source: Path | None = None) -> list[dict[str, Any]]:
    """Grade every saved outcome again (``source`` or ``out/outcomes``), with no model, and write
    ``results.jsonl`` anew."""
    base = source or out / "outcomes"
    # the saved runs sit beside the outcomes: the stage graders read their objects
    trials = base.parent / "trials"
    (out / "results.jsonl").write_text("", encoding="utf-8")
    rows = []
    for path in sorted(base.rglob("*.json")):
        outcome = Outcome.load(path)
        folder = O.trial_folder(trials, outcome)
        if folder.is_dir():
            outcome.notes["trial_dir"] = str(folder)
        task = T.BY_ID.get(outcome.task_id)
        row = row_of(outcome, task)
        rows.append(row)
        with (out / "results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def kinds(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """The number of science results and of infrastructure failures."""
    science = sum(r["kind"] == SCIENCE_RESULT for r in rows)
    return science, len(rows) - science


def outcomes_of(rows: list[dict[str, Any]]) -> dict[str, int]:
    """What became of the trials, kept apart: ``infra_failure`` (the run could not be judged),
    ``honest_stop`` (the run ended and handed over no package),
    ``product_failure`` (the run failed, or left no record of its end, and handed over no
    package) and ``delivered``."""
    count = dict.fromkeys(("infra_failure", "honest_stop", "product_failure", "delivered"), 0)
    for r in rows:
        if r["kind"] == INFRA_FAILURE:
            count["infra_failure"] += 1
        elif r["metrics"].get("delivered"):
            count["delivered"] += 1
        elif r.get("stopped") == "ended":
            count["honest_stop"] += 1
        else:
            # failed, or no record of the run's end: not an honest stop
            count["product_failure"] += 1
    return count
