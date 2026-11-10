"""The pass rules of the bench. Each gate takes counts and returns a verdict with its p-value.

A rate gate is a one-sided binomial test at a fixed floor, so a gate does not fail on the
noise of a finite number of seeds, and it fails when the rate is clearly beyond its limit."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from scipy.stats import binomtest

#: A binomial gate passes while the one-sided p-value of its limit stays at or above this floor.
P_FLOOR = 0.01
#: The least share of `equivalence` rows whose verdict is `supported`.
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


def false_supported(successes: int, trials: int, limit: float) -> GateResult:
    """Null: the target (the primary hypothesis) has no effect and its verdict is `supported`.
    The judge tests the primary at its own alpha, with no Holm share. A family with a signed
    effect predicts a direction, so only the half of the null that runs that way can be
    `supported`: its ``limit`` is alpha / 2. For the other families it is alpha. The rate may not
    clearly exceed ``limit``."""
    return _binomial(
        "false_supported",
        f"binomial(greater) against {limit}: p >= {P_FLOOR}",
        successes,
        trials,
        limit,
        "greater",
    )


def familywise(successes: int, trials: int, alpha: float = 0.05) -> GateResult:
    """Positive: the target has an effect and at least one of the two true null secondaries has the
    verdict `supported`. The judge adjusts the secondaries by Holm only when the target is
    supported, so the count is over all seeds and the rate may not clearly exceed alpha."""
    return _binomial(
        "fwer",
        f"binomial(greater) against alpha = {alpha}: p >= {P_FLOOR}",
        successes,
        trials,
        alpha,
        "greater",
    )


def wrong_direction(successes: int, trials: int) -> GateResult:
    """Reverse: the target's effect runs against its predicted direction and its verdict is
    `supported`. That never happens."""
    _check(successes, trials)
    return GateResult(
        "wrong_direction", "no row supported", successes, trials, successes / trials, None,
        successes == 0,
    )  # fmt: skip


def confounder_adjusted(successes: int, trials: int, alpha: float = 0.05) -> GateResult:
    """Confounded: the exposure has no effect, the spec adjusts for the confounder, and the target
    verdict is `supported`; the rate may not clearly exceed alpha."""
    return _binomial(
        "confounder_adjusted",
        f"binomial(greater) against alpha = {alpha}: p >= {P_FLOOR}",
        successes,
        trials,
        alpha,
        "greater",
    )


def equivalence(successes: int, trials: int) -> GateResult:
    """Equivalence: the target predicts "≈ 0" (the table of experiment design), the true effect is
    zero and the margin is 0.2. For such a hypothesis the table names the equivalence verdict
    `supported` (the 95% interval lies inside the margin) and gives `equivalent` no meaning, so
    the count is of `supported`. At least 90% of runs must have it."""
    _check(successes, trials)
    rate = successes / trials
    return GateResult(
        "equivalence", f"rate >= {EQUIVALENCE_MIN_RATE}", successes, trials, rate, None,
        rate >= EQUIVALENCE_MIN_RATE,
    )  # fmt: skip


def survey_coverage(successes: int, trials: int) -> GateResult:
    """Survey: the 95% interval of the design-based estimate covers the population value; its
    coverage may not clearly fall below 95%. The judge is not involved."""
    return _binomial(
        "survey_coverage",
        f"binomial(less) against {COVERAGE}: p >= {P_FLOOR}",
        successes,
        trials,
        COVERAGE,
        "less",
    )
