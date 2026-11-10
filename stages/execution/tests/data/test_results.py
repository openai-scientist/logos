import time

import numpy as np
import pandas as pd
import pytest

from logos_execution.data.results import program_result, result_digest
from tests.data.builders import card as card_of
from tests.data.builders import program, survey, survey_card, variable

ALL = np.ones(2000, dtype=bool)


def test_a_planted_coefficient_is_recovered_with_small_p_values():
    result = program_result(
        program(), survey_card(), survey(effect=0.8), ALL, seed=3, permutation_k=50
    )
    estimate = result["estimate"]
    assert estimate["metric"] == "linear_coefficient"
    assert estimate["value"] == pytest.approx(0.8, abs=0.1)
    assert estimate["p_value"] < 0.001
    assert result["permutation_p"] == pytest.approx(1 / 51)
    assert result["permutation_floor"] == pytest.approx(1 / 51)
    assert result["not_computed"] is None
    assert result["fallback"] is None
    assert result["n_used"] == 2000
    assert result["outcome_sd"] == pytest.approx(1.0, abs=0.15)
    assert {d["check"] for d in result["diagnostics"]} >= {"heteroscedasticity"}
    assert result["experiment_id"] == "H1-main"
    assert (result["hypothesis_id"], result["kind"]) == ("H1", "main")


def test_without_an_effect_the_permutation_p_is_rarely_small():
    started = time.monotonic()
    card = survey_card()
    small = 0
    for seed in range(100):
        frame = survey(n=120, seed=seed)
        found = program_result(
            program(), card, frame, np.ones(120, dtype=bool), seed=seed, permutation_k=20
        )["permutation_p"]
        small += found <= 0.05
    assert small <= 10
    assert time.monotonic() - started < 20


def test_a_program_that_does_not_compute_gives_the_reason_and_no_estimate():
    broken = program(outcome=["missing_column"])
    result = program_result(broken, survey_card(), survey(), ALL, seed=1, permutation_k=5)
    assert result["estimate"] is None
    assert result["not_computed"] == "missing_variable"
    assert result["permutation_p"] is None
    assert result["n_used"] == 0


def test_the_declared_fallback_is_named_when_its_condition_holds():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {"group": ["a"] * 10 + ["b"] * 10, "y": rng.permutation(["yes"] * 4 + ["no"] * 16)}
    )
    card = card_of(
        variable("group", 0, "nominal", ("a", "b")), variable("y", 1, "nominal", ("no", "yes"))
    )
    this = program(
        family="chi_square",
        covariates=[],
        event_level="yes",
        fallbacks=[{"when": "expected_cell_below_5", "use": "fisher_exact"}],
    )
    result = program_result(this, card, frame, np.ones(20, dtype=bool), seed=1, permutation_k=5)
    assert result["fallback"] == "fisher_exact"
    assert result["estimate"]["metric"] == "log_odds_ratio"
    assert result["outcome_sd"] is None


def test_the_digest_ignores_the_run_time_only():
    result = program_result(
        program(), survey_card(), survey(effect=0.5), ALL, seed=3, permutation_k=5
    )
    again = {**result, "seconds": result["seconds"] + 5}
    assert result_digest(result) == result_digest(again)
    changed = {**result, "n_used": result["n_used"] - 1}
    assert result_digest(changed) != result_digest(result)


def test_the_same_rows_give_the_same_digest():
    kwargs = dict(seed=3, permutation_k=5)
    first = program_result(program(), survey_card(), survey(effect=0.5), ALL, **kwargs)
    second = program_result(program(), survey_card(), survey(effect=0.5), ALL, **kwargs)
    assert result_digest(first) == result_digest(second)
