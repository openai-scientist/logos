"""What the design could have seen, read after the result (Gelman & Carlin 2014).

For a difference read with standard error ``se``, suppose the true difference is the smallest one
that matters (the SESOI the design locked). Then, for a two-sided test at ``alpha``:

- ``power``: the chance the estimate is significant;
- ``type_s``: of the significant estimates, the share with the wrong sign;
- ``exaggeration`` (type M): how many times larger than the true difference a significant
  estimate is, on average.

It reads the design, not the result: a low power and a large exaggeration say that a significant
estimate of this design would overstate the effect, whatever this estimate is. It is computed for
a difference with a margin only; a description, a stability and a screen have none. The estimate
is taken as normal with ``se`` (the bootstrap's spread of its draws), so with few folds it is an
approximation, said in its note."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict
from scipy import stats

from logos_execution.evidence import Evidence


class Sensitivity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    true_difference: float
    se: float
    alpha: float
    power: float
    type_s: float
    exaggeration: float | None
    note: str = (
        "If the true difference were the smallest that matters (Gelman & Carlin 2014), before "
        "any adjustment; the estimate taken as normal. It says nothing of an estimate that lies "
        "many standard errors beyond the margin: the exaggeration holds only if the truth is the "
        "margin itself."
    )


def retrodesign(true_difference: float, se: float, alpha: float = 0.05) -> Sensitivity:
    """Power, type S and type M of a two-sided test at ``alpha`` of a normal estimate with
    standard error ``se`` when the truth is ``true_difference``."""
    if se <= 0 or true_difference == 0:
        raise ValueError("a retrodesign needs a positive standard error and a nonzero truth")
    d = abs(true_difference)
    c = stats.norm.ppf(1 - alpha / 2) * se
    upper = stats.norm.sf((c - d) / se)  # significant with the right sign
    lower = stats.norm.cdf((-c - d) / se)  # significant with the wrong sign
    power = upper + lower
    # E[|X|; |X| > c] for X ~ N(d, se): the two tails of a normal, in closed form
    above = d * upper + se * stats.norm.pdf((c - d) / se)
    below = -d * lower + se * stats.norm.pdf((-c - d) / se)
    exaggeration = (above + below) / (d * power) if power > 0 else None
    return Sensitivity(
        true_difference=true_difference,
        se=se,
        alpha=alpha,
        power=float(power),
        type_s=float(lower / power) if power > 0 else 0.0,
        exaggeration=None if exaggeration is None else float(exaggeration),
    )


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
