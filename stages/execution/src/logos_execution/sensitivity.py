"""What the design could have seen, read after the result (Gelman & Carlin 2014).

For a difference read with standard error ``se``, suppose the true difference is the smallest one
that matters (the SESOI the design locked). Then, for a two-sided test at ``alpha``:

- ``power``: the chance the estimate is significant;
- ``type_s``: of the significant estimates, the share with the wrong sign;
- ``exaggeration`` (type M): how many times larger than the true difference a significant
  estimate is, on average.

It reads the design, not the result: a low power and a large exaggeration say that a significant
estimate of this design would overstate the effect, whatever this estimate is. It is computed for
a difference with a margin only; a description, a stability and a screen have none. The test is
the one the result was read with: a t test on its degrees of freedom, whose measured spread varies
from study to study, or a normal one where it has none (the bootstrap's spread of its draws)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from logos_design.standard import load
from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize, stats

from logos_execution.evidence import Evidence

#: the chance of seeing the size that matters a study is asked to have
POWER = float(load().data["diagnosis"]["power_target"])


class Sensitivity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    true_difference: float
    se: float
    alpha: float
    power: float
    type_s: float
    exaggeration: float | None
    #: the degrees of freedom of the t test it is read under; none: a normal one
    df: float | None = Field(default=None, exclude_if=lambda v: v is None)
    note: str = (
        "If the true difference were the smallest that matters (Gelman & Carlin 2014), before "
        "any adjustment, under the test the result was read with. It says nothing of an estimate "
        "that lies many standard errors beyond the margin: the exaggeration holds only if the "
        "truth is the margin itself."
    )


@lru_cache(maxsize=64)
def _critical(df: float | None, alpha: float) -> np.ndarray:
    """How many true standard errors an estimate must lie from zero to be significant, over the
    spreads studies of ``df`` degrees of freedom measure, each as likely."""
    if df is None:
        return np.array([stats.norm.ppf(1 - alpha / 2)])
    at = (np.arange(20_000) + 0.5) / 20_000
    return stats.t.ppf(1 - alpha / 2, df) * np.sqrt(stats.chi2.ppf(at, df) / df)


def retrodesign(
    true_difference: float, se: float, alpha: float = 0.05, df: float | None = None
) -> Sensitivity:
    """Power, type S and type M of a two-sided test at ``alpha`` of an estimate with standard
    error ``se`` (``df`` degrees of freedom) when the truth is ``true_difference``."""
    if se <= 0 or true_difference == 0:
        raise ValueError("a retrodesign needs a positive standard error and a nonzero truth")
    d, c = abs(true_difference) / se, _critical(df, alpha)
    upper = stats.norm.sf(c - d)  # significant with the right sign
    lower = stats.norm.cdf(-c - d)  # significant with the wrong sign
    power = float(np.mean(upper + lower))
    # E[|X|; |X| > c] for X ~ N(d, 1): the two tails of a normal, in closed form
    size = d * (upper - lower) + stats.norm.pdf(c - d) + stats.norm.pdf(-c - d)
    return Sensitivity(
        true_difference=true_difference,
        se=se,
        alpha=alpha,
        df=df,
        power=power,
        type_s=float(np.mean(lower)) / power if power > 0 else 0.0,
        exaggeration=float(np.mean(size)) / (d * power) if power > 0 else None,
    )


def needed_se(true_difference: float, df: float | None, alpha: float) -> float:
    """The largest standard error that still gives ``POWER`` at ``true_difference``."""
    short = lambda x: retrodesign(x, 1.0, alpha, df).power - POWER  # noqa: E731
    return abs(true_difference) / float(optimize.brentq(short, 1e-6, 1e4))


def spread_of(evidence: Evidence) -> float | None:
    """The standard error a retrodesign reads: the evidence's own, or the spread of the
    bootstrap draws; None for a spread of origins, which tests nothing."""
    if evidence.method == "paired_bootstrap":
        draws = evidence.draws
        if len(draws) < 2:
            return None
        mean = sum(draws) / len(draws)
        return math.sqrt(sum((x - mean) ** 2 for x in draws) / (len(draws) - 1))
    if evidence.method == "spread":
        return None
    return evidence.se
