"""``report.md``: one table of branch by model by measure, with bootstrap intervals, the paired
differences between columns, the smallest difference the suite can detect, and the infrastructure
failure rate.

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


def per_task(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    """The mean of ``metric`` over the trials of each task that has it."""
    values: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["kind"] == "science_result" and metric in r["metrics"]:
            values[r["task"]].append(r["metrics"][metric])
    return {t: float(np.mean(v)) for t, v in values.items()}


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
    a: dict[str, float], b: dict[str, float], rng: np.random.Generator, rate: bool
) -> dict[str, Any]:
    """The difference of two columns on the tasks both have, with its interval and the smallest
    difference that many tasks can detect (``None`` where it cannot be estimated)."""
    shared = sorted(set(a) & set(b))
    if not shared:
        return {"n": 0}
    diff = np.array([a[t] - b[t] for t in shared])
    mean, low, high = bootstrap(diff, rng)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if sd == 0:
        sd = WORST_SD if rate else float("nan")
    mde = mde_of(sd, len(diff))
    return {"n": len(shared), "mean": mean, "low": low, "high": high,
            "mde": mde if mde == mde else None}  # fmt: skip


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
        "bootstrap interval over tasks). `not measured`: no trial saved the stage's objects or "
        "planted anything the stage's graders look for.",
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
                if len(values) == 0
                else fmt(*bootstrap(values, rng), True) + f" n={len(values)}"
            )
        lines.append(f"| {stage}: {value} | " + " | ".join(cells) + " |")
    lines += ["", head.format("grader (passed/applied trials)"), "|---|" + "---|" * len(columns)]
    for stage, (_, keys) in STAGES.items():
        for key in keys:
            cells = []
            for c in columns:
                seen = [
                    r["checks"][key]["status"]
                    for r in by_col[c]
                    if r["kind"] == "science_result"
                    and r["checks"].get(key, {}).get("status") not in (None, "na")
                ]
                cells.append(f"{seen.count('pass')}/{len(seen)}" if seen else "not measured")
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
        f"({infra / len(rows):.0%}). Infrastructure failures are reported and never scored.",
        "",
        "## Trials and infrastructure failures",
        "",
        "| column | trials | science_result | infra_failure | infra rate | tasks |",
        "|---|---|---|---|---|---|",
    ]
    for c in columns:
        s, i = runner.kinds(by_col[c])
        tasks = len({r["task"] for r in by_col[c]})
        lines.append(f"| {c} | {len(by_col[c])} | {s} | {i} | {i / len(by_col[c]):.0%} | {tasks} |")
    lines += [
        "",
        "## Measures",
        "",
        "Mean over tasks, with a 95% bootstrap interval over tasks.",
        "",
    ]
    lines += ["| measure | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for metric in runner.METRICS:
        cells = []
        for c in columns:
            values = np.array(list(per_task(by_col[c], metric).values()))
            cells.append(fmt(*bootstrap(values, rng), rate=metric in RATES) + f" n={len(values)}")
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    lines += stage_block(by_col, columns, rng)
    lines += ["", "## Paired differences", ""]
    if len(columns) < 2:
        lines.append("Only one column: no pair to compare.")
    else:
        lines += ["| measure | A | B | tasks | A - B [95% CI] | smallest detectable |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for metric in runner.METRICS:
            for a, b in combinations(columns, 2):
                got = paired(
                    per_task(by_col[a], metric), per_task(by_col[b], metric), rng, metric in RATES
                )
                if got["n"]:
                    mde = "not estimable" if got["mde"] is None else f"{got['mde']:.2f}"
                    lines.append(
                        f"| {metric} | {a} | {b} | {got['n']} | {got['mean']:+.2f} "
                        f"[{got['low']:+.2f}, {got['high']:+.2f}] | {mde} |"
                    )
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
