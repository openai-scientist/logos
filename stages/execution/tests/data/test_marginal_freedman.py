"""The average marginal effect of a logistic main result and the Freedman-Lane row of a linear
one, as the engine computes them on the confirmation rows."""

import numpy as np
import pandas as pd
import pytest
from logos_engine.disclosure import small_cells
from logos_tables.quality import disclosure_violations

from logos_execution.data.results import freedman_lane_body, null_bins, program_result
from tests.data.builders import card as card_of
from tests.data.builders import program, survey, survey_card, variable


def logistic_card():
    return card_of(
        variable("group", 0, "nominal", ("a", "b")),
        variable("age", 1, "scale"),
        variable("hit", 2, "nominal", ("no", "yes")),
    )


def logistic_frame(n: int = 1500, seed: int = 2) -> pd.DataFrame:
    frame = survey(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    chance = 1 / (1 + np.exp(-(-0.3 + 0.9 * (frame["group"] == "b") + 0.4 * frame["age"])))
    frame["hit"] = np.where(rng.random(n) < chance, "yes", "no")
    return frame


def logistic_program(**changes):
    fields = {
        "family": "logistic_regression",
        "outcome": ["hit"],
        "event_level": "yes",
        "covariates": ["age"],
    }
    return program(**(fields | changes))


def test_a_logistic_main_result_holds_its_average_marginal_effect():
    frame = logistic_frame()
    result = program_result(
        logistic_program(), logistic_card(), frame, np.ones(len(frame), dtype=bool), 3, 5
    )
    margin = result["marginal_effect"]
    assert margin["kind"] == "difference" and margin["ci_level"] == 0.95
    assert margin["ci_low"] < margin["value"] < margin["ci_high"]
    # the exposed minus the reference probability: 0.9 on the log odds scale is about 0.2 here
    assert margin["value"] == pytest.approx(0.2, abs=0.06)
    assert margin["n_used"] == result["n_used"] == len(frame)


def test_the_freedman_lane_row_of_a_planted_effect_has_a_small_p():
    frame = survey(n=300, effect=0.8)
    body = freedman_lane_body(
        program(covariates=["age"]), survey_card(), frame, np.ones(300, dtype=bool), 3, 199
    )
    assert body["status"] == "computed" and body["permutations"] == 199
    assert body["p_value"] == pytest.approx(1 / 200) and body["permutation_floor"] == 1 / 200
    assert body["n_used"] == 300
    # the null the p reads against: one count per permutation, and the observed t beyond them all
    null = body["null"]
    assert sum(b["permutations"] for b in null["bins"]) == 199
    assert null["observed"] == body["t"] and null["bins"][-1]["bin_high"] == body["t"] > 0


def test_the_null_bins_with_one_to_four_permutations_are_no_small_cell_to_either_check():
    draws = (0.0,) * 1 + (1.0,) * 2 + (2.0,) * 3 + (3.0,) * 4
    null = null_bins(draws, 3.0)
    tallies = [b["permutations"] for b in null["bins"] if b["permutations"]]
    assert {1, 2, 3, 4} <= set(tallies)  # the small tallies are really there
    assert small_cells({"null": null}, 5) == [] and disclosure_violations({"null": null}, 5) == []


def test_on_null_tables_the_freedman_lane_p_is_above_005_about_95_percent_of_the_time():
    card, above = survey_card(), 0
    for seed in range(200):
        frame = survey(n=80, seed=seed)
        body = freedman_lane_body(
            program(covariates=["age"]), card, frame, np.ones(80, dtype=bool), seed, 99
        )
        above += body["p_value"] > 0.05
    assert 180 <= above <= 200  # 95% of 200 is 190; the binomial spread is about 3
