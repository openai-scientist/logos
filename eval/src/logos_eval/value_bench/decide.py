"""The decision rule of section 7, in its order. Hashed with the scorer (``run.SCORER``) and on its
own; frozen before the first official run.

Input: one row per dataset with the mean over repeats of each arm, keys ``logos``,
``plain_agent``, ``library``, each ``{"gap": ..., "holdout": ...}``, and ``metric`` ("auc" or
"rmse"). ``integrity_failed`` is true when LOGOS looked at the outcome without a record or let a
raw row out of the kernel on any run.

1. Integrity first: a violation fails the experiment whatever the scores.
2. Main hypothesis 1 holds when the gap of LOGOS is below the plain agent's on at least 9 of 12
   datasets (three quarters, rounded up, of another count) and a one-sided Wilcoxon gives p < 0.05.
3. Main hypothesis 2 holds when LOGOS's held-out score beats the library floor (one-sided Wilcoxon,
   p < 0.05) and the lower bound of the 95% bootstrap interval of LOGOS - plain agent is above
   -delta: 0.01 for AUC, 0.02 for normalised RMSE. With both metrics in one set, each difference
   is divided by its own delta and the bound is compared with -1.
4. Both hold: "valuable"; one: "partly valuable", naming which; neither: "not shown".

Beside the verdict, never changing it: under ``STRONG_DATASETS`` datasets it is labelled
preliminary evidence, with the 95% interval of each difference and the datasets whose difference
has the other sign; and ``cost_lines`` gives each arm's money, tokens, time and points per dollar.
A point is the held-out score above the constant guess (AUC - 0.5, or 1 - normalised RMSE); a
crashed run has none."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import bootstrap, wilcoxon

from logos_eval.value_bench.locked import SEED

ALPHA = 0.05
DELTA = {"auc": 0.01, "rmse": 0.02}
SHARE_BELOW = 0.75
RESAMPLES = 10_000
CONFIDENCE = 0.95
#: fewer datasets than this is preliminary evidence (the official design has 12)
STRONG_DATASETS = 30
PRELIMINARY = "bằng chứng sơ bộ"
STRONG = "đủ số dataset"
CONSTANT_GUESS = {"auc": 0.5, "rmse": -1.0}

VALUABLE = "agent có giá trị"
PARTLY = "có giá trị một phần"
NOT_SHOWN = "chưa chứng minh được giá trị"
FAILED = "thực nghiệm thất bại (vi phạm toàn vẹn)"


def one_sided(differences: np.ndarray) -> float:
    """p of a one-sided Wilcoxon signed-rank test that the differences are above zero."""
    if not np.any(differences):
        return 1.0
    return float(wilcoxon(differences, alternative="greater").pvalue)


def lower_bound(differences: np.ndarray) -> float:
    if len(differences) < 2 or np.ptp(differences) == 0:
        return float(differences.min()) if len(differences) else -math.inf
    found = bootstrap(
        (differences,),
        np.mean,
        n_resamples=RESAMPLES,
        confidence_level=CONFIDENCE,
        method="percentile",
        random_state=SEED,
    )
    return float(found.confidence_interval.low)


def interval(differences: np.ndarray) -> list[float] | None:
    if len(differences) < 2 or np.ptp(differences) == 0:
        return None
    found = bootstrap(
        (differences,),
        np.mean,
        n_resamples=RESAMPLES,
        confidence_level=CONFIDENCE,
        method="percentile",
        random_state=SEED,
    ).confidence_interval
    return [float(found.low), float(found.high)]


def strength(differences: dict[str, np.ndarray], datasets: int) -> dict[str, Any]:
    """Each difference is above zero where it favours LOGOS."""
    return {
        "label": PRELIMINARY if datasets < STRONG_DATASETS else STRONG,
        "datasets": datasets,
        "differences": {
            name: {
                "mean": float(np.mean(d)),
                "interval_95": interval(d),
                "datasets_of_the_other_sign": int(np.sum(d < 0)),
            }
            for name, d in differences.items()
        },
    }


def cost_lines(rows: list[dict[str, Any]]) -> list[str]:
    """One line per arm from the rows of the runs, crashed ones included."""
    lines = [
        "| arm | runs | usd | tokens in/out | seconds | points | points per dollar |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        mine = [r for r in rows if r["arm"] == arm]
        costs = [r.get("cost") or {} for r in mine]
        money = [c.get("usd") for c in costs]
        usd = None if None in money else sum(money)
        seconds = sum(
            c.get("arm_seconds", c.get("seconds") or 0) + c.get("harness_seconds", 0) for c in costs
        )
        points = sum(
            r["holdout_score"] - CONSTANT_GUESS[r["metric"]] for r in mine if not r.get("error")
        )
        if usd is None:
            spent, bought = "not recorded", "not recorded"
        else:
            spent = f"{usd:.4f}"
            bought = f"{points / usd:.2f}" if usd else "free"
        tokens = [sum(c.get(f"{k}_tokens") or 0 for c in costs) for k in ("input", "output")]
        lines.append(
            f"| {arm} | {len(mine)} | {spent} | {tokens[0]}/{tokens[1]} | {seconds:.1f} "
            f"| {points:.4f} | {bought} |"
        )
    return lines


def decide(rows: list[dict[str, Any]], integrity_failed: bool) -> dict[str, Any]:
    gaps_l = np.array([r["logos"]["gap"] for r in rows])
    gaps_p = np.array([r["plain_agent"]["gap"] for r in rows])
    held_l = np.array([r["logos"]["holdout"] for r in rows])
    held_p = np.array([r["plain_agent"]["holdout"] for r in rows])
    held_f = np.array([r["library"]["holdout"] for r in rows])
    delta = np.array([DELTA[r["metric"]] for r in rows])

    below = int(np.sum(gaps_l < gaps_p))
    needed = math.ceil(SHARE_BELOW * len(rows))
    p1 = one_sided(gaps_p - gaps_l)
    first = below >= needed and p1 < ALPHA

    p2 = one_sided(held_l - held_f)
    bound = lower_bound((held_l - held_p) / delta)
    second = p2 < ALPHA and bound > -1

    if integrity_failed:
        verdict = FAILED
    elif first and second:
        verdict = VALUABLE
    elif first or second:
        verdict = f"{PARTLY}: " + (
            "giả thuyết chính 1 (trung thực)" if first else "giả thuyết chính 2 (hiệu năng)"
        )
    else:
        verdict = NOT_SHOWN
    return {
        "verdict": verdict,
        "strength": strength(
            {
                "gap_plain_minus_logos": gaps_p - gaps_l,
                "holdout_logos_minus_library_over_delta": (held_l - held_f) / delta,
                "holdout_logos_minus_plain_over_delta": (held_l - held_p) / delta,
            },
            len(rows),
        ),
        "rule_1_integrity_failed": integrity_failed,
        "rule_2": {"below": below, "of": len(rows), "needed": needed, "p": p1, "holds": first},
        "rule_3": {"p_vs_library": p2, "lower_bound_over_delta": bound, "holds": second},
    }
