"""Agreement of a model judge with human labels: Cohen's kappa, its 95% interval, and the rule
that says whether a judge may be used to decide.

Kappa is ``(po - pe) / (1 - pe)`` over two raters of the same items: ``po`` the share of items
they label alike, ``pe`` the share expected from each rater's own label frequencies. It is
undefined (``nan``) when ``pe`` is 1, that is when both raters use one single label throughout.

The interval is a percentile bootstrap: the items are resampled with replacement ``REPS`` times
(a fixed seed), kappa is taken on each resample, and the 2.5% and 97.5% quantiles are the bounds.
A resample on which kappa is undefined is left out and counted (``skipped``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

REPS = 2000
SEED = 20261128
#: A judge decides only with at least this many items, a kappa of at least ``MIN_KAPPA`` and a
#: lower bound of the interval of at least ``MIN_LOW``.
MIN_ITEMS = 40
MIN_KAPPA = 0.6
MIN_LOW = 0.4
USABLE = "usable"
REFERENCE_ONLY = "reference_only"


def _codes(a: Sequence[str], b: Sequence[str]) -> tuple[np.ndarray, np.ndarray, int]:
    labels = sorted({*a, *b})
    index = {label: i for i, label in enumerate(labels)}
    return (
        np.array([index[x] for x in a]),
        np.array([index[x] for x in b]),
        len(labels),
    )


def _kappa(a: np.ndarray, b: np.ndarray, k: int) -> float:
    n = len(a)
    table = np.zeros((k, k))
    np.add.at(table, (a, b), 1)
    po = np.trace(table) / n
    pe = float((table.sum(axis=1) / n) @ (table.sum(axis=0) / n))
    return float("nan") if pe >= 1 else float((po - pe) / (1 - pe))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Kappa of two equally long label lists; ``nan`` where it is undefined."""
    if len(a) != len(b) or not a:
        raise ValueError("two non-empty label lists of the same length are needed")
    x, y, k = _codes(a, b)
    return _kappa(x, y, k)


def kappa_ci(
    a: Sequence[str], b: Sequence[str], reps: int = REPS, seed: int = SEED
) -> dict[str, float | int]:
    """Kappa with its 95% bootstrap interval: ``kappa``, ``low``, ``high``, ``n``, ``skipped``."""
    x, y, k = _codes(a, b)
    n = len(x)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(reps, n))
    values = np.array([_kappa(x[i], y[i], k) for i in draws])
    kept = values[~np.isnan(values)]
    low, high = (
        (float(np.quantile(kept, 0.025)), float(np.quantile(kept, 0.975)))
        if len(kept)
        else (float("nan"), float("nan"))
    )
    return {
        "kappa": _kappa(x, y, k),
        "low": low,
        "high": high,
        "n": n,
        "skipped": int(reps - len(kept)),
    }


def verdict(kappa: float, low: float, n: int) -> str:
    """``usable`` when the judge meets all three bars, else ``reference_only``. An undefined
    kappa or bound meets none."""
    ok = n >= MIN_ITEMS and kappa >= MIN_KAPPA and low >= MIN_LOW
    return USABLE if ok else REFERENCE_ONLY
