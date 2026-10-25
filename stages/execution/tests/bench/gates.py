"""The pass rules of the bench. Each gate takes counts and returns a verdict with its p-value.

A rate gate is a one-sided binomial test at a fixed floor, so a gate does not fail on the
noise of a finite number of seeds, and it fails when the rate is clearly beyond its limit."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from scipy.stats import binomtest

#: A binomial gate passes while the one-sided p-value of its limit stays at or above this floor.
P_FLOOR = 0.01
#: The least share of `equivalence` rows that must be `supported`.
EQUIVALENCE_MIN_RATE = 0.90
#: The coverage the survey interval claims.
COVERAGE = 0.95


@dataclass(frozen=True)
class GateResult:
    gate: str
    rule: str
    successes: int
    trials: int
    rate: float
    p_value: float | None
    passed: bool

    def to_json(self) -> dict:
        return asdict(self)


def _check(successes: int, trials: int) -> None:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError(f"counts {successes}/{trials} are not a valid binomial sample")


def _binomial(
    gate: str, rule: str, successes: int, trials: int, limit: float, alternative: str
) -> GateResult:
    _check(successes, trials)
    p_value = float(binomtest(successes, trials, limit, alternative=alternative).pvalue)
    return GateResult(
        gate, rule, successes, trials, successes / trials, p_value, p_value >= P_FLOOR
    )


def false_supported(successes: int, trials: int, alpha: float = 0.05) -> GateResult:
    """A target row with no effect is `supported`: its rate may not clearly exceed alpha / 3 (the
    Holm bound of three primary rows)."""
    return _binomial(
        "false_supported",
        f"binomial(greater) against alpha/3 = {alpha / 3:.4f}: p >= {P_FLOOR}",
        successes,
        trials,
        alpha / 3,
        "greater",
    )


def familywise(successes: int, trials: int, alpha: float = 0.05) -> GateResult:
    """Any of the two true null rows of a run is `supported`: the rate may not clearly exceed
    alpha."""
    return _binomial(
        "fwer",
        f"binomial(greater) against alpha = {alpha}: p >= {P_FLOOR}",
        successes,
        trials,
        alpha,
        "greater",
    )


def wrong_direction(successes: int, trials: int) -> GateResult:
    """A target row whose effect runs against the prediction is never `supported`."""
    _check(successes, trials)
    return GateResult(
        "wrong_direction", "no row supported", successes, trials, successes / trials, None,
        successes == 0,
    )  # fmt: skip


def confounder_adjusted(successes: int, trials: int, alpha: float = 0.05) -> GateResult:
    """With the confounder in the spec, a target with no effect is `supported` at most at alpha."""
    return _binomial(
        "confounder_adjusted",
        f"binomial(greater) against alpha = {alpha}: p >= {P_FLOOR}",
        successes,
        trials,
        alpha,
        "greater",
    )


def equivalence(successes: int, trials: int) -> GateResult:
    """A true zero inside the margin is `supported` in at least 90% of runs."""
    _check(successes, trials)
    rate = successes / trials
    return GateResult(
        "equivalence", f"rate >= {EQUIVALENCE_MIN_RATE}", successes, trials, rate, None,
        rate >= EQUIVALENCE_MIN_RATE,
    )  # fmt: skip


def survey_coverage(successes: int, trials: int) -> GateResult:
    """The 95% interval of the design-based estimate covers the population value; its coverage
    may not clearly fall below 95%."""
    return _binomial(
        "survey_coverage",
        f"binomial(less) against {COVERAGE}: p >= {P_FLOOR}",
        successes,
        trials,
        COVERAGE,
        "less",
    )
