"""The null Monte Carlo gate of a redesign tested on the reserve rows.

Bar, written before the run: over simulated tables with no effect, where the redesign is chosen
after looking at the confirmation rows (the covariate set with the larger absolute test
statistic), the share of redesigns that earn the tier must be at most alpha (0.05), and so must
the share whose e-value, divided by the family of the reserve rows, reaches 1 / alpha. A planted
effect must earn the tier, so the check can fail."""

import numpy as np
import pytest

from logos_execution.data.results import program_result
from logos_execution.redesign import family_size, try_variant
from logos_execution.report.records import e_value
from logos_execution.settings import ExecutionSettings
from tests.data.builders import program, survey, survey_card

ALPHA = 0.05
SIMULATIONS = 400
ROWS = 600
SETS = ([], ["age"])


def _chosen_after_looking(frame, confirmation, seed):
    """The covariate set whose test on the confirmation rows is the more extreme."""
    seen = []
    for covariates in SETS:
        found = program_result(
            program(covariates=covariates), survey_card(), frame, confirmation, seed, 0
        )
        seen.append(
            abs(
                found["estimate"]["value"]
                / (found["estimate"]["ci_high"] - found["estimate"]["ci_low"])
            )
        )
    return SETS[int(np.argmax(seen))]


def _run(seed, effect):
    frame = survey(n=ROWS, effect=effect, seed=seed)
    reserve = np.random.default_rng(seed).random(ROWS) < 0.5
    covariates = _chosen_after_looking(frame, ~reserve, seed)
    family = family_size(ExecutionSettings())
    test = try_variant(
        program(experiment_id="H1-main-redesign-1", covariates=covariates, role="exploratory"),
        survey_card(),
        frame,
        reserve,
        direction=">0",
        family=family,
        alpha=ALPHA,
        seed=seed,
    )
    return test, family


def test_the_family_counts_the_candidates_and_the_redesigns_in_advance():
    assert family_size(ExecutionSettings()) == 5 + 1
    assert family_size(ExecutionSettings(redesigns_on_reserve=2), prior_reserve_tests=3) == 10


@pytest.mark.slow
def test_a_redesign_chosen_after_looking_is_rarely_a_candidate_under_the_null():
    tiered = rejected = 0
    for seed in range(SIMULATIONS):
        test, family = _run(seed, effect=0.0)
        assert test["computed"]
        tiered += test["tier"] == "reserve"
        rejected += e_value(test["p_one_sided"]) / family >= 1 / ALPHA
    assert tiered / SIMULATIONS <= ALPHA
    assert rejected / SIMULATIONS <= ALPHA


def test_a_planted_effect_earns_the_tier():
    hits = sum(_run(seed, effect=0.6)[0]["tier"] == "reserve" for seed in range(20))
    assert hits >= 18


def test_an_effect_pointing_against_the_rule_earns_no_tier():
    test, _ = _run(3, effect=-0.6)
    assert test["sign_agrees"] is False and test["tier"] is None


def test_a_variant_that_cannot_be_computed_says_why():
    frame = survey(n=ROWS, seed=1)
    none = np.zeros(ROWS, dtype=bool)
    test = try_variant(
        program(covariates=[]),
        survey_card(),
        frame,
        none,
        direction=">0",
        family=6,
        alpha=ALPHA,
        seed=1,
    )
    assert test["computed"] is False and test["tier"] is None and test["reason"]
