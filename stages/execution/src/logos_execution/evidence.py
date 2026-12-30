"""What a result's tests are read from.

A difference (or an estimate) comes with one of three kinds of evidence, the one the standard
names for the scheme the design locked:

- ``corrected_resampled_t``: the differences of the folds of repeated cross-validation. Folds
  share training rows, so their variance is corrected by ``n_test / n_train`` (Nadeau & Bengio
  2003; Bouckaert & Frank 2004): the standard error of the mean is
  ``sd * sqrt(1 / J + n_test / n_train)`` over ``J`` folds of ``R`` repeats, with the degrees
  of freedom of one repeat, ``J / R - 1`` (Bouckaert 2003: the folds of the repeats read the
  same rows again, so their spread is known from far fewer independent values than ``J``).
  With ``J - 1``, the interval implied a spread of 0.031 where the estimates of two models that
  know nothing spread 0.037, and held 0 in 354 of 400 studies (the bench's calibration, 1000
  rows, 5 folds of 5 repeats).
- ``paired_bootstrap``: the difference on the sealed rows, scored once, and its bootstrap draws
  (both models scored on the same draw). A one-sided p-value is the share of draws on the other
  side, counted with the observed one (Davison & Hinkley 1997, eq. 4.11).
- ``registered_interval``: the 95% interval a registered method gives (a difference of groups,
  a description); its standard error is the half-width over the quantile of its t distribution
  (over z when the method gave no degrees of freedom).

``spread`` holds the differences of a few time origins: the standard reads their spread and
leaves the decision to the confirmation, so it carries no test."""

from __future__ import annotations

import math
from typing import Literal

from logos_design.standard import ALPHA
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

Method = Literal["corrected_resampled_t", "paired_bootstrap", "registered_interval", "spread"]


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Method
    estimate: float
    #: the standard error (t and registered interval); the bootstrap reads its draws instead
    se: float | None = None
    df: float | None = None
    draws: list[float] = Field(default=[], repr=False)
    #: what the evidence counts: folds, rows or units
    n: int
    #: the values it was made from, for a reader: the differences by fold or origin
    values: list[float] = []
    #: the middle of the interval where it is not the estimate (two shares: Agresti & Caffo 2000)
    centre: float | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def middle(self) -> float:
        return self.estimate if self.centre is None else self.centre

    @property
    def tested(self) -> bool:
        return self.method != "spread"

    def flipped(self) -> Evidence:
        """The same evidence read the other way round (a metric where lower is better)."""
        return self.model_copy(
            update={
                "estimate": -self.estimate,
                "centre": None if self.centre is None else -self.centre,
                "draws": [-d for d in self.draws],
                "values": [-v for v in self.values],
            }
        )

    def p_above(self, c: float) -> float:
        """The one-sided p-value against ``difference <= c``: small when the difference is
        clearly above ``c``."""
        if not self.tested:
            raise ValueError("a spread of a few origins is not tested")
        if self.method == "paired_bootstrap":
            below = sum(1 for d in self.draws if d <= c)
            return (below + 1) / (len(self.draws) + 1)
        assert self.se is not None
        if self.se <= 0:
            return 0.0 if self.middle > c else 1.0
        t = (self.middle - c) / self.se
        if self.df is not None:
            return float(stats.t.sf(t, self.df))
        return float(stats.norm.sf(t))

    def p_below(self, c: float) -> float:
        """The one-sided p-value against ``difference >= c``."""
        return self.flipped().p_above(-c)

    def interval(self, level: float = 1 - ALPHA) -> tuple[float, float]:
        """The interval shown beside the conclusion; the conclusion follows the tests."""
        if self.method == "spread":
            return (min(self.values), max(self.values))
        if self.method == "paired_bootstrap":
            ordered = sorted(self.draws)
            tail = (1 - level) / 2
            low = ordered[max(0, math.floor(tail * len(ordered)))]
            high = ordered[min(len(ordered) - 1, math.ceil((1 - tail) * len(ordered)) - 1)]
            return (low, high)
        assert self.se is not None
        q = (
            float(stats.t.ppf(1 - (1 - level) / 2, self.df))
            if self.df is not None
            else float(stats.norm.ppf(1 - (1 - level) / 2))
        )
        return (self.middle - q * self.se, self.middle + q * self.se)


def corrected_t(differences: list[float], test_over_train: float, repeats: int = 1) -> Evidence:
    """The corrected resampled t of the fold differences (Nadeau & Bengio 2003), the folds of
    ``repeats`` repeats of a k-fold split of the same rows."""
    j = len(differences)
    if j < 2:
        raise ValueError("a corrected t needs at least two folds")
    mean = sum(differences) / j
    sd = math.sqrt(sum((d - mean) ** 2 for d in differences) / (j - 1))
    se = sd * math.sqrt(1 / j + test_over_train)
    return Evidence(
        method="corrected_resampled_t",
        estimate=mean,
        se=se,
        df=max(1, j // max(1, repeats) - 1),
        n=j,
        values=list(differences),
    )


def bootstrap(estimate: float, draws: list[float], n: int) -> Evidence:
    if len(draws) < 100:
        raise ValueError("a paired bootstrap needs at least 100 draws")
    return Evidence(method="paired_bootstrap", estimate=estimate, draws=list(draws), n=n)


def registered(
    estimate: float, low: float, high: float, n: int, df: float | None = None,
    alpha: float = ALPHA,
) -> Evidence:  # fmt: skip
    """The evidence of a registered method's estimate and its interval at the plan's level
    (95% for 0.05), over ``n`` independent units (or rows, when each is one)."""
    if low > high:
        raise ValueError("the interval's low bound is above its high bound")
    q = float(stats.norm.ppf(1 - alpha / 2) if df is None else stats.t.ppf(1 - alpha / 2, df))
    middle = (low + high) / 2
    return Evidence(
        method="registered_interval", estimate=estimate, se=(high - low) / (2 * q), df=df, n=n,
        centre=middle if abs(middle - estimate) > 1e-9 * (high - low) else None,
    )  # fmt: skip


def fewest_units(alpha: float) -> int:
    """The fewest independent units that can confirm anything at ``alpha``, two-sided: were the
    two models alike, every one of G units would favour the same one with chance 2 / 2**G, so
    with fewer units not even full agreement is rare enough. (A bootstrap over so few units gives
    an interval that looks narrow because few resamples exist.)"""
    return math.ceil(math.log2(2 / alpha))


def fewest_apart(a: int, b: int) -> float:
    """The smallest two-sided p-value two groups of ``a`` and ``b`` independent units can give:
    were the groups alike, every way to deal the units into them would be as likely (the
    permutation argument), so full separation has chance 2 / C(a + b, a)."""
    return 2 / math.comb(a + b, a)


def spread(differences: list[float]) -> Evidence:
    if not differences:
        raise ValueError("no origin to read")
    return Evidence(
        method="spread",
        estimate=sum(differences) / len(differences),
        n=len(differences),
        values=list(differences),
    )
