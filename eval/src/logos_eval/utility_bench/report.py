"""Aggregate the case records: per output, per scenario, with a paired bootstrap of the difference
between the arms, and the bars of the protocol."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from logos_eval.utility_bench.protocol import PROTOCOL

BOOT = PROTOCOL["design"]["bootstrap"]
#: The three primary metrics, one per output, and the guard of the hypotheses.
PRIMARY = {
    "hypotheses": ("hypotheses", "bad_flagged"),
    "design": ("design", "score"),
    "conclusion": ("conclusion", "correct"),
}
GUARD = ("hypotheses", "good_kept")
COMPONENTS = {
    "conclusion": (
        "right_decision",
        "scope_ok",
        "sign_error",
        "abs_error",
        "ci_cover",
        "unsupported",
        "correct",
    ),
    "design": ("score",),
    "hypotheses": ("good_kept", "bad_flagged", "bad_labelled", "top_pick_sound"),
}
CHECKS = ("population", "covariates", "cluster", "missing_code", "units", "information")
CLEAN = "clean"
CLEAN_FLOOR, CLEAN_CI_FLOOR = -0.02, -0.05


def _value(record: dict[str, Any], arm: str, output: str, metric: str) -> float:
    cell = record["arms"][arm][output]
    if output == "design" and metric in CHECKS:
        cell = cell["checks"]
    value = cell.get(metric)
    return float("nan") if value is None else float(value)


def series(records: list[dict[str, Any]], arm: str, output: str, metric: str) -> np.ndarray:
    return np.array([_value(r, arm, output, metric) for r in records])


def difference(
    records: list[dict[str, Any]], output: str, metric: str, resamples: int | None = None
) -> dict[str, float | int]:
    """The mean of (dataset - naive) over the cases where both are defined, and the bootstrap
    interval of that mean, cases drawn again inside their scenario."""
    diff = series(records, "dataset", output, metric) - series(records, "naive", output, metric)
    scenarios = np.array([r["scenario"] for r in records])
    keep = ~np.isnan(diff)
    diff, scenarios = diff[keep], scenarios[keep]
    if len(diff) == 0:
        return {"n": 0, "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(BOOT["seed"])
    groups = [np.flatnonzero(scenarios == s) for s in dict.fromkeys(scenarios)]
    means = np.empty(resamples or BOOT["resamples"])
    for i in range(len(means)):
        drawn = np.concatenate([rng.choice(g, len(g)) for g in groups])
        means[i] = diff[drawn].mean()
    tail = (1 - BOOT["level"]) / 2
    return {
        "n": int(len(diff)),
        "mean": float(diff.mean()),
        "low": float(np.quantile(means, tail)),
        "high": float(np.quantile(means, 1 - tail)),
    }


def _mean(records: list[dict[str, Any]], arm: str, output: str, metric: str) -> float:
    values = series(records, arm, output, metric)
    return float(np.nanmean(values)) if not np.all(np.isnan(values)) else float("nan")


def _moves(records: list[dict[str, Any]], output: str, metric: str) -> dict[str, int]:
    diff = series(records, "dataset", output, metric) - series(records, "naive", output, metric)
    diff = diff[~np.isnan(diff)]
    return {
        "better": int((diff > 1e-9).sum()),
        "same": int((np.abs(diff) <= 1e-9).sum()),
        "worse": int((diff < -1e-9).sum()),
    }


def by_scenario(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["scenario"]].append(record)
    table: dict[str, Any] = {}
    for scenario, rows in groups.items():
        entry: dict[str, Any] = {"cases": len(rows)}
        for output, metrics in COMPONENTS.items():
            entry[output] = {
                m: {
                    "naive": _mean(rows, "naive", output, m),
                    "dataset": _mean(rows, "dataset", output, m),
                }
                for m in metrics
            }
        for output, (out, metric) in PRIMARY.items():
            entry[output]["moves"] = _moves(rows, out, metric)
        entry["design_checks"] = {
            c: {
                "naive": _mean(rows, "naive", "design", c),
                "dataset": _mean(rows, "dataset", "design", c),
            }
            for c in CHECKS
        }
        table[scenario] = entry
    return table


def bars(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The bars of the protocol, with the numbers they rest on."""
    defect = [r for r in records if r["scenario"] != CLEAN]
    clean = [r for r in records if r["scenario"] == CLEAN]
    out: dict[str, Any] = {"defect_cases": {}, "clean_cases": {}, "guard": {}}
    for output, (o, m) in PRIMARY.items():
        d = difference(defect, o, m)
        out["defect_cases"][output] = {**d, "met": bool(d["low"] > 0)}
        c = difference(clean, o, m)
        out["clean_cases"][output] = {
            **c,
            "met": bool(c["mean"] >= CLEAN_FLOOR and c["low"] > CLEAN_CI_FLOOR),
        }
    g = difference(records, *GUARD)
    out["guard"] = {**g, "met": bool(g["mean"] >= CLEAN_FLOOR)}
    out["all_met"] = (
        all(v["met"] for part in (out["defect_cases"], out["clean_cases"]) for v in part.values())
        and out["guard"]["met"]
    )
    return out


def actions_fired(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        for action in record["actions"]:
            counts[action] += 1
    return dict(sorted(counts.items()))


def checks_reported(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        for check in record["reported"]:
            counts[check] += 1
    return dict(sorted(counts.items()))
