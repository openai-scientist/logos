"""The exact rules the bench reads its counts by.

- ``clopper_pearson``: the exact interval of a count over a count, at any level.
- ``reading``: an estimate is printed first; the reading against a reference mark comes after it.
  A look before the last planned one spends alpha / looks and may only refute.
- ``power_of_reading`` and ``runs_needed``: by the exact binomial, how often n runs at a true rate
  meet the mark, and the fewest runs that meet it with power 0.80.
- ``noninferior``: paired runs of two arms on the same tables; the bootstrap draws whole tables (the
  cluster), fixed seed; not worse when the lower bound of the difference is above -0.10.
- ``pass_hat_k``: the chance that k repeats of one task all pass, averaged over tasks.
- ``icc``, ``design_effect``: how much runs on the same table resemble each other.

Taken from ``trust/stats.py`` of ff72bfe39; its three-state verdict is now ``reading``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import beta, binom, norm

LEVEL = 0.95
POWER = 0.80
MARGIN = 0.10
RESAMPLES = 10_000
SEED = 20261208
#: fewer tables than this is preliminary evidence
STRONG_TABLES = 30

MEETS, MISSES, NOT_ENOUGH = "meets", "misses", "not enough evidence"


def clopper_pearson(k: int, n: int, level: float = LEVEL) -> tuple[float, float]:
    if not 0 <= k <= n or n == 0:
        raise ValueError(f"{k} of {n} is not a count over a count")
    tail = (1 - level) / 2
    low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k))
    return low, high


def reading(k: int, n: int, mark: float, *, below: bool = True, look: int = 1,
            looks: int = 1) -> dict[str, Any]:  # fmt: skip
    """The estimate of a rate, its interval, and how it reads against ``mark``: a rate that should
    stay ``below`` the mark (a false confirmation) or reach above it (power). At a look before the
    last, alpha is spent over the planned looks and the reading may only refute."""
    if not 1 <= look <= looks:
        raise ValueError(f"look {look} is not one of the {looks} planned")
    low, high = clopper_pearson(k, n, 1 - (1 - LEVEL) / looks)
    read = read_against(low, high, mark, "below" if below else "above")
    # a look before the last may only refute
    said = read if read == MISSES or look == looks else NOT_ENOUGH
    out: dict[str, Any] = {"n": k, "of": n, "estimate": k / n, "low": low, "high": high,
                           "mark": mark, "reading": said}  # fmt: skip
    if said == NOT_ENOUGH and look == looks:
        rate = k / n
        if (below and rate < mark) or (not below and rate > mark):
            out["runs_needed"] = runs_needed(rate, mark, below=below)
    return out


def _bounds(n: int, level: float, upper: bool) -> np.ndarray:
    k = np.arange(n + 1)
    tail = (1 - level) / 2
    with np.errstate(invalid="ignore"):
        if upper:
            b = beta.ppf(1 - tail, k + 1, np.maximum(n - k, 1))
            return np.where(k == n, 1.0, b)
        b = beta.ppf(tail, np.maximum(k, 1), n - k + 1)
        return np.where(k == 0, 0.0, b)


def power_of_reading(n: int, rate: float, mark: float, *, below: bool = True,
                     level: float = LEVEL) -> float:  # fmt: skip
    """The chance that n runs at a true ``rate`` meet the mark."""
    bounds = _bounds(n, level, upper=below)
    meeting = np.flatnonzero(bounds <= mark if below else bounds >= mark)
    return float(binom.pmf(meeting, n, rate).sum())


def runs_needed(rate: float, mark: float, *, below: bool = True, power: float = POWER,
                level: float = LEVEL, most: int = 5000) -> int | None:  # fmt: skip
    """The fewest runs that meet the mark with ``power`` at a true ``rate``; None past ``most``."""
    if (below and rate >= mark) or (not below and rate <= mark):
        return None
    for n in range(1, most + 1):
        if power_of_reading(n, rate, mark, below=below, level=level) >= power:
            return n
    return None


def noninferiority_runs(discordance: float, margin: float = MARGIN, level: float = LEVEL,
                        power: float = POWER) -> int:  # fmt: skip
    """Paired runs for a true difference of zero; ``discordance`` the share of pairs that differ."""
    z = norm.ppf(1 - (1 - level) / 2) + norm.ppf(power)
    return math.ceil(z**2 * discordance / margin**2 - 1e-9)


def noninferior(a: Sequence[float], b: Sequence[float], clusters: Sequence[str],
                margin: float = MARGIN, resamples: int = RESAMPLES,
                seed: int = SEED) -> dict[str, Any]:  # fmt: skip
    """Is arm a not worse than arm b by more than ``margin``? Runs are paired by index, each pair
    on one table; the bootstrap draws whole tables."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    names = list(dict.fromkeys(clusters))
    if len(diff) != len(clusters) or not names:
        raise ValueError("one table per pair, and at least one pair")
    index = np.array([names.index(c) for c in clusters])
    sums = np.bincount(index, weights=diff, minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    drawn = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {"difference": float(diff.mean()), "low": low, "high": high, "margin": margin,
            "not_worse": low > -margin, "pairs": len(diff), "tables": len(names),
            "preliminary": len(names) < STRONG_TABLES}  # fmt: skip


def cluster_share(counts: Sequence[tuple[int, int]], resamples: int = RESAMPLES,
                  seed: int = SEED) -> dict[str, Any]:  # fmt: skip
    """A pooled share n / of whose clusters (tables) are drawn whole, fixed seed: the 95%
    percentile interval of the bootstrap beside the exact one, which takes every unit as
    independent. ``counts`` holds (n, of) per table; a draw with nothing counted is left out."""
    held = [(n, of) for n, of in counts if of]
    if not held:
        raise ValueError("no table counts anything")
    n = np.array([c[0] for c in held], dtype=float)
    of = np.array([c[1] for c in held], dtype=float)
    drawn = np.random.default_rng(seed).integers(0, len(held), size=(resamples, len(held)))
    shares = n[drawn].sum(axis=1) / of[drawn].sum(axis=1)
    low, high = (float(x) for x in np.percentile(shares, [2.5, 97.5]))
    return {"estimate": float(n.sum() / of.sum()), "low": low, "high": high,
            "tables": len(held), "preliminary": len(held) < STRONG_TABLES}  # fmt: skip


def icc_of_counts(counts: Sequence[tuple[int, int]]) -> float | None:
    """The ICC of the units (each a 0 or a 1) of tables given as (n, of); None when there are
    fewer than two tables or no more units than tables."""
    groups = [[1.0] * n + [0.0] * (of - n) for n, of in counts if of]
    try:
        return icc(groups)
    except ValueError:
        return None


def pass_hat_k(counts: Sequence[tuple[int, int]], k: int) -> float:
    """``counts`` holds (passes, repeats) per task; pass^k is the mean of C(c, k) / C(n, k)."""
    if not counts or any(n < k for _, n in counts):
        raise ValueError(f"every task needs at least {k} repeats")
    return float(np.mean([math.comb(c, k) / math.comb(n, k) for c, n in counts]))


def icc(groups: Sequence[Sequence[float]]) -> float:
    """The intraclass correlation of one-way ANOVA, with unequal group sizes."""
    held = [np.asarray(g, dtype=float) for g in groups if len(g)]
    sizes = np.array([len(g) for g in held], dtype=float)
    total, g = sizes.sum(), len(held)
    if g < 2 or total <= g:
        raise ValueError("two groups and more values than groups are needed")
    grand = np.concatenate(held).mean()
    between = sum(n * (x.mean() - grand) ** 2 for n, x in zip(sizes, held, strict=True))
    within = sum(((x - x.mean()) ** 2).sum() for x in held)
    msb, msw = between / (g - 1), within / (total - g)
    k0 = (total - (sizes**2).sum() / total) / (g - 1)
    denominator = msb + (k0 - 1) * msw
    return float((msb - msw) / denominator) if denominator else 0.0


def design_effect(intraclass: float, mean_cluster_size: float) -> float:
    return 1 + (mean_cluster_size - 1) * intraclass


# ---- the reading rule, bounds from missing data, pass^3 ------------------------------------

#: a reading of a pilot only describes: its label is added to every reading
DESCRIBES = "descriptive"


def read_against(low: float, high: float, mark: float | tuple[float, float], passes: str) -> str:
    """The [L, U] rule against a mark T. ``below`` (lower is better): meets
    when U <= T, misses when L > T. ``above`` (higher is better): meets when L >= T, misses when
    U < T. ``within`` a two-sided band: meets inside it, misses apart from it. Otherwise not
    enough evidence."""
    if passes == "below":
        return MEETS if high <= mark else MISSES if low > mark else NOT_ENOUGH
    if passes == "above":
        return MEETS if low >= mark else MISSES if high < mark else NOT_ENOUGH
    if passes == "within":
        a, b = mark  # type: ignore[misc]
        inside, apart = a <= low and high <= b, high < a or low > b
        return MEETS if inside else MISSES if apart else NOT_ENOUGH
    raise ValueError(f"a mark passes below, above or within, not {passes!r}")


def labelled(reading_: str, level: str) -> str:
    """A reading as printed: in a pilot (the descriptive level) it says it only describes."""
    return f"{reading_} ({DESCRIBES})" if level == DESCRIBES else reading_


def logos_minus(logos: float, other: float, *, lower_is_better: bool) -> float:
    """The comparison sign: positive means LOGOS is better. An error rate is
    the comparator minus LOGOS; a success rate is LOGOS minus the comparator."""
    return other - logos if lower_is_better else logos - other


def read_difference(low: float, margin: float | None = None) -> str:
    """A difference with the sign of ``logos_minus``: better only when its lower bound is above
    0; not worse only when it is above minus the approved margin; else not enough evidence (which
    does not show LOGOS is worse)."""
    if low > 0:
        return "LOGOS better"
    if margin is not None and low > -margin:
        return "not worse"
    return NOT_ENOUGH


#: the bounds of x/(N-u) are what the missing runs could be, not a confidence interval
BOUNDS_NOTE = "bounds from missing data, not a confidence interval"


def missing_bounds(x: int, n: int, u: int) -> dict[str, Any]:
    """x events among n runs of which u lost the decisive evidence: the rate
    x/(N-u) over the runs that can be told, and the bounds [x/N, (x+u)/N]. N = 0: nothing. N = u:
    bounds [0, 1] and no rate."""
    if not 0 <= u <= n or not 0 <= x <= n - u:
        raise ValueError(f"{x} events, {u} lost, of {n} runs is not a count")
    if n == 0:
        return {"x": 0, "n": 0, "u": 0, "rate": None, "lowest": None, "highest": None,
                "note": "no run: nothing to estimate"}  # fmt: skip
    rate = None if n == u else round(x / (n - u), 4)
    return {"x": x, "n": n, "u": u, "rate": rate, "lowest": round(x / n, 4),
            "highest": round((x + u) / n, 4), "note": BOUNDS_NOTE}  # fmt: skip


def pass_cubed(cases: dict[str, Sequence[bool]], planned: dict[str, int],
               mixed: dict[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
    """pass^3: cases valid in all 3 of their 3 planned runs, over cases that ran
    all 3. ``mixed``: cases whose runs are not repetitions of one another, with what differs:
    named and never counted. A stopped run that started is one not valid. Never the cube of a
    mean rate. "not measured" when no case has 3 planned repetitions."""
    three = [c for c, k in planned.items() if k == 3]
    if not three:
        return {"pass3": "not measured", "why": "no case has 3 planned repetitions"}
    done = [c for c in three if len(cases.get(c) or []) >= 3]
    short = sorted(set(three) - set(done) - set(mixed or {}))
    held = [list(cases[c])[:3] for c in done]
    runs = [v for h in held for v in h]
    out: dict[str, Any] = {
        "pass3_n": sum(all(h) for h in held), "pass3_of": len(done),
        "runs_valid": sum(runs), "runs": len(runs), "cases_missing_runs": short,
        "cases_mixed": dict(mixed or {}),
        "first_run_valid": sum(h[0] for h in held),
    }  # fmt: skip
    out["pass3"] = f"{out['pass3_n']}/{out['pass3_of']}" if done else "not estimable: 0 cases"
    for i in range(3):
        out[f"valid_at_run_{i + 1}"] = f"{sum(h[i] for h in held)}/{len(held)}"
    return out
