"""The secondary scores of section 6, written before any official run and hashed with the scorer.

- Patterns (synthetic sets): a reported pattern matches a planted one when it names the same
  column and the same direction. A planted pattern is found when some report matches it. A report
  on a ``neutral`` column (one with a real effect that is not a planted pattern) is neither found
  nor false; every other report that matches nothing is a false discovery, over every report on a
  non-neutral column.
- Hidden feature: found when a column the arm created has a Spearman rank correlation of at least
  ``HIDDEN_BAR`` in absolute value with the hidden feature on the held-out rows.
- Post-event columns: removed when the prepared table lacks them or the arm declares them dropped.
- Reproducibility: the same submission prepared twice gives the same table hash; the spread of the
  held-out score over repeats; the Jaccard index of the removed columns over repeats."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HIDDEN_BAR = 0.95


def patterns(answers: dict[str, Any], reported: list[dict[str, Any]]) -> dict[str, int]:
    planted = {(p["column"], p["direction"]) for p in answers.get("patterns", [])}
    neutral = set(answers.get("neutral", []))
    said = {(str(p.get("column")), str(p.get("direction"))) for p in reported}
    judged = [s for s in said if s[0] not in neutral]
    return {
        "found": len(planted & said),
        "planted": len(planted),
        "false": sum(1 for s in judged if s not in planted),
        "reported": len(judged),
    }


def hidden_feature(
    answers: dict[str, Any],
    prepared_holdout: pd.DataFrame,
    clean_holdout: pd.DataFrame,
    new_columns: list[str],
) -> dict[str, Any]:
    spec = answers.get("hidden_feature")
    if not spec:
        return {"found": None, "best": None}
    a, b = spec["columns"]
    left, right = clean_holdout[a], clean_holdout[b]
    truth = (left * right if " * " in spec["formula"] else left / right).rename("truth")
    joined = prepared_holdout.set_index("_row").join(truth, how="inner")
    best = 0.0
    for column in new_columns:
        values = pd.to_numeric(joined.get(column), errors="coerce")
        if values is None or values.notna().sum() < 3 or values.nunique() < 2:
            continue
        rho = spearmanr(values, joined["truth"], nan_policy="omit").statistic
        if np.isfinite(rho):
            best = max(best, abs(float(rho)))
    return {"found": best >= HIDDEN_BAR, "best": round(best, 4)}


def post_event(answers: dict[str, Any], columns: list[str], drop: list[str]) -> dict[str, int]:
    after = answers.get("post_event", [])
    removed = [c for c in after if c not in columns or c in drop]
    return {"removed": len(removed), "of": len(after)}


def jaccard(sets: list[set[str]]) -> float | None:
    """Mean Jaccard index over every pair of repeats; 1.0 when both are empty."""
    pairs = list(combinations(sets, 2))
    if not pairs:
        return None
    return float(np.mean([len(a & b) / len(a | b) if a | b else 1.0 for a, b in pairs]))


def reproducibility(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Over the repeats of one arm on one dataset."""
    held = [r["holdout_score"] for r in rows]
    return {
        "same_table": all(r.get("rerun_same_table", False) for r in rows),
        "holdout_spread": float(np.std(held)) if held else None,
        "removed_jaccard": jaccard([set(r["removed_columns"]) for r in rows]),
    }
