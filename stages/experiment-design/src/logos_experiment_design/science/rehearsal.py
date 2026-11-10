"""Rehearsal of a planned analysis on a twin whose exposure is scrambled.

The exposure is shuffled among the rows (within strata or within unit when given) before every
run, so no relation between the exposure and the outcome is left, real or planted. The runs show
whether the program computes on a table of this shape and whether its test rejects more often than
its level allows (model misfit). A result holds counts and the rate of rejection under no relation,
never an estimate of the relation of the plan."""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Callable, Sequence

import pandas as pd
from logos_analysis.program import estimate_program, prepare
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_tables.scramble import scrambled
from scipy import stats

from logos_experiment_design.science.diagnosis import DiagnosisError

#: How many different reasons a result lists for runs that did not compute.
SHOWN_FAILURES = 3


def rehearse(
    program: IndexedExperiment,
    card: DataCard,
    draw: Callable[[int, int], pd.DataFrame],
    n: int,
    permutations: int,
    alpha: float,
    seed: int,
    within: Sequence[str] = (),
) -> dict:
    """Run ``program`` ``permutations`` times on one twin of ``n`` rows (``draw(n, seed)``), the
    exposure shuffled among the rows of each group of ``within`` each time.

    ``rejections`` counts the runs whose p value is below ``alpha``. ``misfit`` lists a run that
    did not compute, and a rejection count that a test at level ``alpha`` calls too high for a
    level of ``alpha`` (the binomial tail of the count is below ``alpha``). Raises
    ``DiagnosisError`` when the program does not compute on the twin or a ``within`` column is
    not in its prepared frame."""
    twin = prepare(program, card, draw(n, seed), seed)
    if isinstance(twin, str):
        raise DiagnosisError(f"the program does not compute on the twin ({twin})")
    missing = [c for c in (*twin.row.exposure, *within) if c not in twin.frame.columns]
    if missing:
        raise DiagnosisError(f"the columns {', '.join(missing)} are not in the prepared twin")
    ran = rejections = 0
    failures: Counter[str] = Counter()
    for i in range(permutations):
        frame = twin.frame
        for column in twin.row.exposure:
            # one seed for every exposure column keeps the columns of one exposure together
            frame = scrambled(frame, column, list(within), seed + 1 + i)
        result = estimate_program(dataclasses.replace(twin, frame=frame))
        if isinstance(result, str):
            failures[result] += 1
            continue
        ran += 1
        rejections += int(result.p_value < alpha)
    misfit = [
        f"{count} of {permutations} runs did not compute: {why}" for why, count in failures.items()
    ]
    if ran and stats.binom.sf(rejections - 1, ran, alpha) < alpha:
        misfit.append(
            f"the test rejected in {rejections} of {ran} runs with no relation left, more often "
            f"than its level of {alpha} allows"
        )
    return {
        "permutations": permutations,
        "ran": ran,
        "failed": permutations - ran,
        "failures": [why for why, _ in failures.most_common(SHOWN_FAILURES)],
        "rejections": rejections,
        "rejection_rate": rejections / ran if ran else 0.0,
        "alpha": alpha,
        "within": list(within),
        "misfit": misfit,
    }
