"""``report.md``: one table of branch by model by measure, with bootstrap intervals, the paired
differences between columns, the smallest difference the suite can detect, and the infrastructure
failure rate.

Intervals resample tasks (the unit; the trials of a task are first averaged), 2000 times, with a
fixed seed. A paired difference resamples the same tasks for both columns. The smallest detectable
difference is 2.8 standard errors of the paired difference (a 5% two-sided test with 80% power);
when the columns share no variation it is taken from the worst case of a rate, so the figure is
never zero because the data were uniform.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from logos_eval.suite import runner
from logos_eval.suite import tasks as T

REPS = 2000
SEED = 20261127
#: 1.96 + 0.84: a two-sided 5% test with 80% power.
POWER_Z = 2.8
#: The standard deviation of the paired difference of two rates in the worst case.
WORST_SD = float(np.sqrt(0.5))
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


def paired(a: dict[str, float], b: dict[str, float], rng: np.random.Generator) -> dict[str, Any]:
    """The difference of two columns on the tasks both have, with its interval and the smallest
    difference that many tasks can detect."""
    shared = sorted(set(a) & set(b))
    if not shared:
        return {"n": 0}
    diff = np.array([a[t] - b[t] for t in shared])
    mean, low, high = bootstrap(diff, rng)
    draws = rng.choice(diff, size=(REPS, len(diff)), replace=True).mean(axis=1)
    sd = float(draws.std()) * np.sqrt(len(diff))
    sd = sd if sd > 0 else WORST_SD
    return {"n": len(shared), "mean": mean, "low": low, "high": high,
            "mde": POWER_Z * sd / np.sqrt(len(diff))}  # fmt: skip


def mde_for(n_tasks: int) -> float:
    """The worst-case smallest detectable difference of a rate over ``n_tasks`` paired tasks."""
    return POWER_Z * WORST_SD / float(np.sqrt(n_tasks)) if n_tasks else float("nan")


def fmt(mean: float, low: float, high: float, rate: bool) -> str:
    if mean != mean:
        return "-"
    return f"{mean:.2f} [{low:.2f}, {high:.2f}]" if rate else f"{mean:.2g} [{low:.2g}, {high:.2g}]"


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
    lines += ["", "## Paired differences", ""]
    if len(columns) < 2:
        lines.append("Only one column: no pair to compare.")
    else:
        lines += ["| measure | A | B | tasks | A - B [95% CI] | smallest detectable |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for metric in runner.METRICS:
            for a, b in combinations(columns, 2):
                got = paired(per_task(by_col[a], metric), per_task(by_col[b], metric), rng)
                if got["n"]:
                    lines.append(
                        f"| {metric} | {a} | {b} | {got['n']} | {got['mean']:+.2f} "
                        f"[{got['low']:+.2f}, {got['high']:+.2f}] | {got['mde']:.2f} |"
                    )
    detect_tasks = [t for t in T.TASKS if "truth_in_ci" in t.graders]
    lines += [
        "",
        "## Smallest detectable difference of the suite",
        "",
        f"A rate over {len(detect_tasks)} tasks that plant a value is detected at a difference of "
        f"{mde_for(len(detect_tasks)):.2f} in the worst case (2.8 standard errors, paired). More "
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
                    if v["status"] == "fail" and k in T.BY_ID[task].graders
                }
                zero.append(f"- {c}, {task}: " + "; ".join(f"{k}: {d}" for k, d in reasons.items()))
    lines += zero or ["None."]
    return "\n".join(lines) + "\n"


def write(out: Path, rows: list[dict[str, Any]]) -> Path:
    path = out / "report.md"
    path.write_text(render(rows), encoding="utf-8")
    return path
