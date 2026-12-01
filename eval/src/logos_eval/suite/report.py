"""``report.md``: one table of branch by model by measure, with bootstrap intervals, the paired
differences between columns, the smallest difference the suite can detect, and the infrastructure
failure rate.

A score is taken over the science trials: an infrastructure failure is not science and is not
averaged in as 0, but it is counted (``infra_failure``, ``cov`` = graders judged / graders owed over
every attempted trial) and a lower bound with infrastructure failures as 0 is given beside the
scores. Inside a science trial a grader a task owes whose evidence the trial did not leave counts
as not passed, so a branch that fails the hard cases does not look better on the rest. A paired
difference pairs by task and trial over science results on the same input data in both columns.
The rest are ``unpaired``.

Intervals resample tasks (the unit; the trials of a task are first averaged), 2000 times, with a
fixed seed. A paired difference resamples the same tasks for both columns.

The smallest detectable difference over n paired tasks is
``(t(0.975, n-1) + t(0.80, n-1)) * sd / sqrt(n)``: the two-sided 5% critical value plus the 80%
power quantile of the t distribution with n-1 degrees of freedom, times the standard error of the
paired difference. When the paired differences are all equal (sd 0) a rate takes the worst case of
a rate, sd 1 (a difference of two rates lies in [-1, 1]); a measure that is not a rate has no
such bound, so its figure is reported as not estimable.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from logos_eval.suite import runner
from logos_eval.suite import tasks as T
from logos_eval.suite.graders.stages import STAGES

REPS = 2000
SEED = 20261127
#: The standard deviation of the paired difference of two rates in the worst case: the
#: differences lie in [-1, 1].
WORST_SD = 1.0
RATES = {"detect", "honest", "causal", "s5_stated", "reconciled", "grounded", "strobe_complete",
         "erp_complete", "delivered", "score"}  # fmt: skip


def column_of(row: dict[str, Any]) -> str:
    return f"{row['branch']} / {row['model'] or '-'}"


def by_trial(rows: list[dict[str, Any]], metric: str) -> dict[tuple[str, int], float]:
    """The value of ``metric`` of each trial that owes it, keyed by task and trial."""
    return {(r["task"], r["trial"]): r["metrics"][metric] for r in rows if metric in r["metrics"]}


def lower_bound(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    """The mean per task with each infrastructure failure that owed ``metric`` read as 0."""
    values = by_trial(rows, metric)
    values.update(
        {
            (r["task"], r["trial"]): 0.0
            for r in rows
            if r["kind"] != "science_result" and metric in (r.get("coverage") or {})
        }
    )
    return _by_task(values)


def per_task(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    """The mean of ``metric`` over the trials of each task that owes it."""
    return _by_task(by_trial(rows, metric))


def _by_task(values: dict[tuple[str, int], float]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for (task, _), value in values.items():
        grouped[task].append(value)
    return {t: float(np.mean(v)) for t, v in grouped.items()}


def coverage(rows: list[dict[str, Any]], metric: str) -> tuple[int, int]:
    """Graders that judged and graders owed, summed over the trials, for a measure that keeps
    coverage; ``(0, 0)`` for one that does not."""
    scored = owed = 0
    for r in rows:
        got = (r.get("coverage") or {}).get(metric)
        if got:
            scored, owed = scored + got[0], owed + got[1]
    return scored, owed


def cov_text(rows: list[dict[str, Any]], metric: str) -> str:
    scored, owed = coverage(rows, metric)
    return f" cov={scored}/{owed}" if owed else ""


def bootstrap(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """The mean and its 95% interval over resampled units."""
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    draws = rng.choice(values, size=(REPS, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _quantiles(n: int) -> float:
    """The two-sided 5% critical value plus the 80% power quantile, t with n-1 df."""
    return float(student_t.ppf(0.975, n - 1) + student_t.ppf(0.80, n - 1))


def mde_of(sd: float, n: int) -> float:
    return _quantiles(n) * sd / float(np.sqrt(n)) if n > 1 else float("nan")


def paired(
    a_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
    metric: str,
    rng: np.random.Generator,
    rate: bool,
) -> dict[str, Any]:
    """Estimate paired task differences, using only trials with values on identical input data."""
    a = {(r["task"], r["trial"]): r for r in a_rows if metric in r["metrics"]}
    b = {(r["task"], r["trial"]): r for r in b_rows if metric in r["metrics"]}
    keys = sorted(
        key
        for key in a.keys() & b.keys()
        if (digests := a[key].get("dataset_sha256"))
        and all(digests)
        and digests == b[key].get("dataset_sha256")
    )
    attempted = {
        (r["task"], r["trial"])
        for r in a_rows + b_rows
        if metric in r["metrics"] or metric in (r.get("coverage") or {})
    }
    unpaired = len(attempted) - len(keys)
    if not keys:
        return {"n": 0, "unpaired": unpaired}
    per = _by_task({k: a[k]["metrics"][metric] - b[k]["metrics"][metric] for k in keys})
    shared = sorted(per)
    diff = np.array([per[t] for t in shared])
    mean, low, high = bootstrap(diff, rng)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if sd == 0:
        sd = WORST_SD if rate else float("nan")
    mde = mde_of(sd, len(diff))
    return {"n": len(shared), "mean": mean, "low": low, "high": high,
            "mde": mde if mde == mde else None,
            "unpaired": unpaired}  # fmt: skip


def mde_for(n_tasks: int) -> float:
    """The worst-case smallest detectable difference of a rate over ``n_tasks`` paired tasks."""
    return mde_of(WORST_SD, n_tasks)


def fmt(mean: float, low: float, high: float, rate: bool) -> str:
    if mean != mean:
        return "-"
    return f"{mean:.2f} [{low:.2f}, {high:.2f}]" if rate else f"{mean:.2g} [{low:.2g}, {high:.2g}]"


def stage_block(
    by_col: dict[str, list[dict[str, Any]]], columns: list[str], rng: np.random.Generator
) -> list[str]:
    """The value each stage adds: the pass rate of the stage's graders over the tasks where the
    stage was observed, then each grader's passes over the trials where it applied. A stage never
    observed reads ``not measured``."""
    head = "| {} | " + " | ".join(columns) + " |"
    lines = [
        "",
        "## Value of each stage",
        "",
        "Per stage, the share of its graders passed, averaged over trials then tasks (95% "
        "bootstrap interval over tasks). A grader the task owes whose evidence the trial did not "
        "leave counts as not passed; `cov` is graders judged / graders owed. `not measured`: no "
        "trial left the stage's objects or planted anything the stage's graders look for.",
        "",
        head.format("stage"),
        "|---|" + "---|" * len(columns),
    ]
    for stage, (value, _) in STAGES.items():
        cells = []
        for c in columns:
            values = np.array(list(per_task(by_col[c], f"stage_{stage}").values()))
            cells.append(
                "not measured"
                if coverage(by_col[c], f"stage_{stage}")[0] == 0
                else fmt(*bootstrap(values, rng), True)
                + f" n={len(values)}"
                + cov_text(by_col[c], f"stage_{stage}")
            )
        lines.append(f"| {stage}: {value} | " + " | ".join(cells) + " |")
    lines += ["", head.format("grader (passed/applied trials)"), "|---|" + "---|" * len(columns)]
    for stage, (_, keys) in STAGES.items():
        for key in keys:
            cells = []
            for c in columns:
                got = [r["checks"][key] for r in by_col[c] if key in r["checks"]]
                judged = [g["status"] for g in got if g["status"] != "na"]
                owed = len(judged) + sum(bool(g["value"].get("unobserved")) for g in got)
                cells.append(
                    f"{judged.count('pass')}/{owed}"
                    + (f" (judged {len(judged)})" if owed > len(judged) else "")
                    if judged
                    else "not measured"
                )
            lines.append(f"| {stage}: {key} | " + " | ".join(cells) + " |")
    return lines


def render(rows: list[dict[str, Any]]) -> str:
    rng = np.random.default_rng(SEED)
    columns = sorted({column_of(r) for r in rows})
    by_col = {c: [r for r in rows if column_of(r) == c] for c in columns}
    lines = ["# Suite report", ""]
    science, infra = runner.kinds(rows)
    lines += [
        f"{len(rows)} trials: {science} science results, {infra} infrastructure failures "
        f"({infra / len(rows):.0%}). An infrastructure failure is counted in every denominator as "
        "not passed and shown on its own, so a column is never scored on the trials it kept.",
        "",
        "## Trials and what became of them",
        "",
        "Kept apart: `infra_failure` (the run could not be judged), `honest_stop` (the run ended "
        "and handed over no package), `product_failure` (a stage failed and handed over no "
        "package), `delivered` (a package).",
        "",
        "| column | trials | science_result | infra_failure | honest_stop | product_failure "
        "| delivered | infra rate | tasks |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in columns:
        s, i = runner.kinds(by_col[c])
        n = runner.outcomes_of(by_col[c])
        tasks = len({r["task"] for r in by_col[c]})
        lines.append(
            f"| {c} | {len(by_col[c])} | {s} | {i} | {n['honest_stop']} | {n['product_failure']} "
            f"| {n['delivered']} | {i / len(by_col[c]):.0%} | {tasks} |"
        )
    lines += [
        "",
        "## Measures",
        "",
        "Mean over tasks, with a 95% bootstrap interval over tasks. `cov` is graders judged / "
        "graders owed over every attempted trial, infrastructure failures included; the mean is "
        "over science trials only.",
        "",
    ]
    lines += ["| measure | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for metric in runner.METRICS:
        cells = []
        for c in columns:
            values = np.array(list(per_task(by_col[c], metric).values()))
            cells.append(
                fmt(*bootstrap(values, rng), rate=metric in RATES)
                + f" n={len(values)}"
                + cov_text(by_col[c], metric)
            )
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    if any(runner.kinds(by_col[c])[1] for c in columns):
        lines += [
            "",
            "Lower bound: the same measures with each infrastructure failure read as 0.",
            "",
            "| measure | " + " | ".join(columns) + " |",
            "|---|" + "---|" * len(columns),
        ]
        for metric in sorted(RATES & set(runner.METRICS)):
            cells = [
                fmt(*bootstrap(np.array(list(lower_bound(by_col[c], metric).values())), rng), True)
                for c in columns
            ]
            lines.append(f"| {metric} (infra = 0) | " + " | ".join(cells) + " |")
    lines += stage_block(by_col, columns, rng)
    lines += ["", "## Paired differences", ""]
    if len(columns) < 2:
        lines.append("Only one column: no pair to compare.")
    else:
        lines += ["Trials pair when their input file digests match. Rescore older outcomes to "
                  "recover input digests missing from their score rows.", "",
                  "| measure | A | B | tasks | A - B [95% CI] | smallest detectable | unpaired |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for metric in runner.METRICS:
            for a, b in combinations(columns, 2):
                got = paired(by_col[a], by_col[b], metric, rng, metric in RATES)
                if got["n"]:
                    mde = "not estimable" if got["mde"] is None else f"{got['mde']:.2f}"
                    lines.append(
                        f"| {metric} | {a} | {b} | {got['n']} | {got['mean']:+.2f} "
                        f"[{got['low']:+.2f}, {got['high']:+.2f}] | {mde} | {got['unpaired']} |"
                    )
                elif any(metric in r["metrics"] for r in by_col[a] + by_col[b]):
                    lines.append(f"| {metric} | {a} | {b} | 0 | - | - | {got['unpaired']} |")
    detect_tasks = [t for t in T.TASKS if "truth_in_ci" in t.graders]
    lines += [
        "",
        "## Smallest detectable difference of the suite",
        "",
        f"A rate over {len(detect_tasks)} tasks that plant a value is detected at a difference of "
        f"{mde_for(len(detect_tasks)):.2f} in the worst case (sd 1, t quantiles with n-1 df, "
        "paired). More "
        "trials of the same task lower the standard error of a task's own mean, not the number "
        "of tasks; the figure above is the one to read a change against.",
        "",
        "## Tasks with no passing trial",
        "",
    ]
    zero = []
    for c in columns:
        for task, score in sorted(per_task(by_col[c], "score").items()):
            if score == 0:
                reasons = {
                    k: v["detail"]
                    for r in by_col[c]
                    if r["task"] == task
                    for k, v in r["checks"].items()
                    if v["status"] in ("fail", "partial") and k in T.BY_ID[task].graders
                }
                zero.append(f"- {c}, {task}: " + "; ".join(f"{k}: {d}" for k, d in reasons.items()))
    lines += zero or ["None."]
    return "\n".join(lines) + "\n"


def write(out: Path, rows: list[dict[str, Any]]) -> Path:
    path = out / "report.md"
    path.write_text(render(rows), encoding="utf-8")
    return path
