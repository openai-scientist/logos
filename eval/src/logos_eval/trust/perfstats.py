"""Percentiles, and the comparison of two releases on the same topics and seeds.

- ``summary``: median, 95th percentile and maximum of a list of times.
- ``interleave``: the order A B B A, so that the drift of the provider's speed over the hours falls
  on both releases alike.
- ``compare``: the median over packages of the ratio new / old (a package is one topic and seed,
  paired with itself on the other release) and the ratio of the 95th percentiles, with a bootstrap
  that resamples whole packages. "Slower" (or "dearer") when the one-sided 95% lower bound of the
  ratio is above 1.10. Under 30 turns on a side the result is labelled preliminary.
- ``compare_rates``: a rate of failures of each release by exact interval; worse when the intervals
  do not overlap and the new rate is the higher."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from logos_eval.trust import stats
from logos_eval.value_bench.decide import SEED

MARGIN = 1.10
MIN_TURNS = 30
RESAMPLES = 2_000
PRELIMINARY = "sơ bộ"


def percentile(values: Sequence[float], q: float) -> float:
    if not len(values):
        raise ValueError("no values")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def summary(values: Sequence[float]) -> dict[str, Any]:
    """Median, p95 and max; ``n`` is what they count."""
    if not len(values):
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {
        "n": len(values),
        "median": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": float(max(values)),
    }


def interleave(keys: Sequence[str]) -> list[tuple[str, str]]:
    """(release, key) in the order A B B A A B B A ...: each key is run once on each release, and
    the release that goes first alternates from one key to the next."""
    order = []
    for i, key in enumerate(keys):
        first, second = ("A", "B") if i % 2 == 0 else ("B", "A")
        order += [(first, key), (second, key)]
    return order


def _ratios(old: list[np.ndarray], new: list[np.ndarray], picks: np.ndarray) -> np.ndarray:
    """For each row of ``picks`` (package indices): the median over the packages of the ratio of
    the package's new median to its old one (the pairing), and the ratio of the p95 of the turns
    of all the picked packages (a tail does not belong to one package)."""
    pair = np.array([np.median(b) / np.median(a) for a, b in zip(old, new, strict=True)])
    out = np.empty((len(picks), 2))
    for r, pick in enumerate(picks):
        out[r, 0] = np.median(pair[pick])
        out[r, 1] = np.percentile(np.concatenate([new[i] for i in pick]), 95) / np.percentile(
            np.concatenate([old[i] for i in pick]), 95
        )
    return out


def compare(
    old: Mapping[str, Sequence[float]],
    new: Mapping[str, Sequence[float]],
    resamples: int = RESAMPLES,
    seed: int = SEED,
    margin: float = MARGIN,
) -> dict[str, Any]:
    """Old and new: the values (times, or money) of each package, by the key of its topic and seed.
    Only keys both releases ran are compared; the others are named in ``unpaired``. Each ratio comes
    with the 5th and 95th percentile of its bootstrap: the 5th is the one-sided 95% lower bound
    the rule uses, since the question asked is only whether the new release is worse."""
    keys = [k for k in old if k in new and len(old[k]) and len(new[k])]
    if not keys:
        raise ValueError("no topic and seed was run on both releases")
    a = [np.asarray(old[k], dtype=float) for k in keys]
    b = [np.asarray(new[k], dtype=float) for k in keys]
    if any((x <= 0).any() for x in a):
        raise ValueError("a ratio needs old values above zero")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(keys), size=(resamples, len(keys)))
    drawn = _ratios(a, b, picks)
    whole = _ratios(a, b, np.arange(len(keys))[None, :])[0]
    turns = min(sum(len(x) for x in a), sum(len(x) for x in b))
    result: dict[str, Any] = {
        "packages": len(keys),
        "turns": turns,
        "unpaired": sorted((set(old) | set(new)) - set(keys)),
        "label": PRELIMINARY if turns < MIN_TURNS else None,
    }
    for name, column in (("median", 0), ("p95", 1)):
        lo, hi = (float(x) for x in np.percentile(drawn[:, column], [5, 95]))
        result[name] = {
            "ratio": float(whole[column]),
            "interval_90": [lo, hi],
            "worse": lo > margin,
        }
    result["worse"] = result["median"]["worse"]
    result["tail_worse"] = result["p95"]["worse"]
    return result


def compare_rates(
    old: tuple[int, int], new: tuple[int, int], level: float = stats.LEVEL
) -> dict[str, Any]:
    """Failures over runs of each release, each with its exact interval; both counts are kept."""
    (k0, n0), (k1, n1) = old, new
    lo0, hi0 = stats.clopper_pearson(k0, n0, level)
    lo1, hi1 = stats.clopper_pearson(k1, n1, level)
    return {
        "old": {"k": k0, "n": n0, "rate": k0 / n0, "interval": [lo0, hi0]},
        "new": {"k": k1, "n": n1, "rate": k1 / n1, "interval": [lo1, hi1]},
        "worse": lo1 > hi0,
        "better": hi1 < lo0,
    }


def rate_text(k: int, n: int) -> str:
    """A rate is never printed without the counts under it."""
    if n <= 0:
        return f"- ({k}/{n})"
    lo, hi = stats.clopper_pearson(k, n)
    return f"{k / n:.1%} ({k}/{n}, 95%: {lo:.1%}-{hi:.1%})"
