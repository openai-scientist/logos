"""The average marginal effect of a logistic main result and the Freedman-Lane row of a linear
one, as the engine computes them on the confirmation rows."""

import numpy as np
import pandas as pd
import pytest
from logos_contract.handoff import AnalysisPlan

from logos_execution import programs
from logos_execution.data.results import freedman_lane_body, program_result
from tests.data.builders import card as card_of
from tests.data.builders import clustered, program, survey, survey_card, variable
from tests.unit.test_branches import tree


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


def test_a_numeric_exposure_gives_the_average_derivative():
    frame = logistic_frame()
    result = program_result(
        logistic_program(exposure=["age"], covariates=[], reference_level=None),
        logistic_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        3,
        5,
    )
    assert result["marginal_effect"]["kind"] == "derivative"


def test_a_linear_result_a_fork_and_a_failed_fit_hold_no_marginal_effect():
    frame = survey(n=800, effect=0.5)
    keep = np.ones(800, dtype=bool)
    assert "marginal_effect" not in program_result(program(), survey_card(), frame, keep, 3, 5)
    logistic = logistic_frame()
    fork = program_result(
        logistic_program(),
        logistic_card(),
        logistic,
        np.ones(len(logistic), dtype=bool),
        3,
        5,
        kind="fork",
    )
    assert fork["estimate"] is not None and "marginal_effect" not in fork
    broken = program_result(
        logistic_program(outcome=["missing_column"]),
        logistic_card(),
        logistic,
        np.ones(len(logistic), dtype=bool),
        3,
        5,
    )
    assert broken["estimate"] is None and "marginal_effect" not in broken


def test_the_freedman_lane_row_of_a_planted_effect_has_a_small_p():
    frame = survey(n=300, effect=0.8)
    body = freedman_lane_body(
        program(covariates=["age"]), survey_card(), frame, np.ones(300, dtype=bool), 3, 199
    )
    assert body["status"] == "computed" and body["permutations"] == 199
    assert body["p_value"] == pytest.approx(1 / 200) and body["permutation_floor"] == 1 / 200
    assert body["n_used"] == 300


def test_on_null_tables_the_freedman_lane_p_is_above_005_about_95_percent_of_the_time():
    card, above = survey_card(), 0
    for seed in range(200):
        frame = survey(n=80, seed=seed)
        body = freedman_lane_body(
            program(covariates=["age"]), card, frame, np.ones(80, dtype=bool), seed, 99
        )
        above += body["p_value"] > 0.05
    assert 180 <= above <= 200  # 95% of 200 is 190; the binomial spread is about 3


def test_a_table_that_repeats_a_unit_gives_a_gap_not_a_p():
    frame = clustered(1)
    body = freedman_lane_body(
        program(covariates=["age"]), survey_card(), frame, np.ones(len(frame), dtype=bool), 3, 19
    )
    assert body["status"] == "gap" and "exchangeable" in body["gap"]
    body = freedman_lane_body(
        program(covariates=["age"], outcome=["nope"]),
        survey_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        3,
        19,
    )
    assert body["status"] == "gap" and "does not build" in body["gap"]


def plan(entries, **main):
    hypotheses = [
        {
            "id": "H1",
            "program": program(**({"covariates": ["age"]} | main)).model_dump(mode="json"),
        },
        {
            "id": "H2",
            "program": program(
                "H2-main", hypothesis_ids=["H2"], family="mean_difference"
            ).model_dump(mode="json"),
        },
    ]
    return AnalysisPlan(id="plan", version=1, hypotheses=hypotheses, if_then=entries)


def test_the_slot_exists_only_for_a_registered_branch_and_a_linear_main_program_with_a_covariate():
    entries = tree()
    found = [s.entry_id for s in programs.slots(plan(entries), sensitivity=True)]
    assert found == ["H1-main", "H2-main", "H1-sensitivity", "H2-sensitivity", "H1-freedman-lane"]
    assert [s.entry_id for s in programs.slots(plan(entries))] == ["H1-main", "H2-main"]
    unregistered = [e for e in entries if e["signal"] != "linear_with_covariates"]
    assert "H1-freedman-lane" not in [
        s.entry_id for s in programs.slots(plan(unregistered), sensitivity=True)
    ]
    assert "H1-freedman-lane" not in [
        s.entry_id for s in programs.slots(plan(entries, covariates=[]), sensitivity=True)
    ]
