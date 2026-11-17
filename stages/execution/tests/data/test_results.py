import time

import numpy as np
import pytest

from logos_execution.data import results
from logos_execution.data.results import program_result
from logos_execution.data.subgroups import unit_codes, unit_column
from tests.data.builders import clustered, program, survey, survey_card

ALL = np.ones(2000, dtype=bool)


def _prepared(frame, seed=3):
    """The analysis, the observed estimate and the unit of each row, as ``program_result`` has
    them before the permutation test."""
    keep = np.ones(len(frame), dtype=bool)
    analysis = results.prepare(
        program(), survey_card(), frame, seed, keep, unit_column=unit_column(frame)
    )
    run = results.run_program(analysis)
    repeated = unit_codes(frame, run.analysis.frame.index)
    return run.analysis, run.result, None if repeated is None else repeated[1]


@pytest.mark.parametrize(
    "frame",
    [
        survey(effect=0.06, seed=4),
        survey(effect=0.0, seed=5),
        clustered(6, clusters=30, icc=0.5),
        clustered(7, clusters=20, size=12),
    ],
    ids=["small_effect", "no_effect", "units", "units_of_twelve"],
)
def test_a_linear_permutation_counts_by_the_t_alone_as_the_whole_fit_does(frame):
    analysis, observed, units = _prepared(frame)
    fast = results._permutation_p(analysis, observed, 40, 3, units, linear=True)
    whole = results._permutation_p(analysis, observed, 40, 3, units)
    assert fast == whole
    # control: the count is not stuck at either end, so the two paths had draws to disagree on
    assert 1 / 41 < whole[0] < 1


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


def _without_time(result):
    return {k: v for k, v in result.items() if k != "seconds"}


def test_the_same_rows_give_the_same_result_apart_from_the_run_time():
    kwargs = dict(seed=3, permutation_k=5)
    first = program_result(program(), survey_card(), survey(effect=0.5), ALL, **kwargs)
    second = program_result(program(), survey_card(), survey(effect=0.5), ALL, **kwargs)
    assert _without_time(first) == _without_time(second)


def test_with_repeated_units_the_permutation_moves_whole_units():
    results = []
    for seed in range(60):
        frame = clustered(seed, clusters=30, icc=0.5)
        keep = np.ones(len(frame), dtype=bool)
        results.append(
            program_result(program(), survey_card(), frame, keep, seed=seed, permutation_k=20)
        )
    assert results[0]["permutation_units"] == {"column": "school_id", "n_units": 30}
    small = sum(r["permutation_p"] <= 0.05 for r in results)
    assert small <= 9


def _width(result):
    return result["estimate"]["ci_high"] - result["estimate"]["ci_low"]


def test_rows_of_a_repeated_unit_get_standard_errors_clustered_by_the_unit():
    frame = clustered(4, clusters=40, icc=0.5)
    keep = np.ones(len(frame), dtype=bool)
    named = program_result(program(), survey_card(), frame, keep, seed=4, permutation_k=5)
    alone = program_result(
        program(), survey_card(), frame.drop(columns="school_id"), keep, seed=4, permutation_k=5
    )
    assert named["se_method"] == "cluster_cr1" and alone["se_method"] == "hc3"
    assert named["estimate"]["value"] == pytest.approx(alone["estimate"]["value"])
    assert named["estimate"]["residual_df"] == 39
    assert _width(named) > 1.3 * _width(alone)
    (count,) = [d for d in named["diagnostics"] if d["check"] == "few_clusters"]
    assert count["value"] == 40 and not count["bad"]
    assert all(d["check"] != "few_clusters" for d in alone["diagnostics"])
