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
4. Both hold: "valuable"; one: "partly valuable", naming which; neither: "not shown"."""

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
        "rule_1_integrity_failed": integrity_failed,
        "rule_2": {"below": below, "of": len(rows), "needed": needed, "p": p1, "holds": first},
        "rule_3": {"p_vs_library": p2, "lower_bound_over_delta": bound, "holds": second},
    }
