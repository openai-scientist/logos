"""Scores of a screening against the review authors' labels, as counts over counts.

- recall: included records the screening included, over every included record of the pool (one
  the screening never reached counts as missed);
- precision: included records among those the screening included;
- work saved at that recall: the share of the pool the screening excluded, minus the share of
  included records it missed (WSS, Cohen et al. 2006), against screening the whole pool;
- agreement of two screenings of the same pool: records with the same decision over records both
  screened, and the overlap of the included sets (shared over either);
- tokens and seconds per 100 records.

Every rate carries a 95% Wilson interval. The pool keeps every included record and a sample of
the excluded ones, so precision and work saved hold for the pool's prevalence, not the review's.
"""

from __future__ import annotations

import hashlib
import math
from itertools import combinations
from pathlib import Path
from typing import Any

Z = 1.959964


def wilson(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"k": k, "n": n, "rate": None, "low": None, "high": None}
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return {
        "k": k,
        "n": n,
        "rate": p,
        "low": max(0.0, centre - half),
        "high": min(1.0, centre + half),
    }


def confusion(labels: dict[str, bool], decisions: dict[str, bool]) -> dict[str, int]:
    """The 2x2 counts; a record with no decision counts as excluded."""
    tp = fn = fp = tn = 0
    for record, included in labels.items():
        chosen = decisions.get(record, False)
        tp += included and chosen
        fn += included and not chosen
        fp += chosen and not included
        tn += not chosen and not included
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def rates(counts: dict[str, int]) -> dict[str, Any]:
    tp, fn, fp, tn = counts["tp"], counts["fn"], counts["fp"], counts["tn"]
    n = tp + fn + fp + tn
    recall = wilson(tp, tp + fn)
    wss = None
    if n and recall["rate"] is not None:
        wss = (tn + fn) / n - (1 - recall["rate"])
    return {
        **counts,
        "recall": recall,
        "precision": wilson(tp, tp + fp),
        "prevalence": wilson(tp + fn, n),
        "work_saved": wss,
    }


def agreement(screenings: list[dict[str, bool]]) -> dict[str, Any]:
    """Agreement over every pair of screenings of one pool, summed."""
    same = both = shared = either = 0
    for first, second in combinations(screenings, 2):
        common = first.keys() & second.keys()
        both += len(common)
        same += sum(first[r] == second[r] for r in common)
        a = {r for r, inc in first.items() if inc}
        b = {r for r, inc in second.items() if inc}
        shared += len(a & b)
        either += len(a | b)
    return {"same_decision": wilson(same, both), "included_overlap": wilson(shared, either)}


def add(total: dict[str, int], counts: dict[str, int]) -> dict[str, int]:
    return {k: total.get(k, 0) + v for k, v in counts.items()}


def per_100(usage: list[dict[str, dict[str, int]]], seconds: float, records: int) -> dict:
    tokens: dict[str, int] = {}
    for snapshot in usage:
        for role, counts in snapshot.items():
            spent = counts.get("input_tokens", 0) + counts.get("output_tokens", 0)
            tokens[role] = tokens.get(role, 0) + spent
    scale = 100 / records if records else 0
    return {
        "tokens": tokens,
        "tokens_per_100": {role: round(t * scale) for role, t in tokens.items()},
        "seconds": round(seconds, 1),
        "seconds_per_100": round(seconds * scale, 1),
    }


def scorer_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
