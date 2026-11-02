import time

import numpy as np
import pandas as pd
import pytest

from logos_execution.data import results
from logos_execution.data.results import program_result, result_digest
from tests.data.builders import card as card_of
from tests.data.builders import clustered, program, survey, survey_card, variable

ALL = np.ones(2000, dtype=bool)


def test_a_failed_permutation_fit_is_counted_apart_and_not_as_not_extreme(monkeypatch):
    real = results.estimate_program
    calls = {"n": 0}

    def fails_each_second_draw(analysis):
        calls["n"] += 1
        return "no fit" if calls["n"] > 1 and calls["n"] % 2 == 0 else real(analysis)

    monkeypatch.setattr(results, "estimate_program", fails_each_second_draw)
    result = program_result(
        program(), survey_card(), survey(effect=0.8), ALL, seed=3, permutation_k=10
    )
    assert result["permutation_failed"] == 5
    assert result["permutation_p"] == pytest.approx(1 / 6)  # 5 fits, none as extreme


def test_every_permutation_fit_failing_gives_no_permutation_p(monkeypatch):
    real = results.estimate_program
    calls = {"n": 0}

    def fails_after_the_observed_fit(analysis):
        calls["n"] += 1
        return real(analysis) if calls["n"] == 1 else "no fit"

    monkeypatch.setattr(results, "estimate_program", fails_after_the_observed_fit)
    result = program_result(
        program(), survey_card(), survey(effect=0.8), ALL, seed=3, permutation_k=10
    )
    assert result["permutation_failed"] == 10 and result["permutation_p"] is None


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


def test_a_unit_column_with_one_row_per_unit_leaves_the_result_as_it_was():
    frame = survey(n=200, seed=3)
    keep = np.ones(200, dtype=bool)
    plain = program_result(program(), survey_card(), frame, keep, seed=3, permutation_k=20)
    named = program_result(
        program(),
        survey_card(),
        frame.assign(row_id=np.arange(200)),
        keep,
        seed=3,
        permutation_k=20,
    )
    assert "permutation_units" not in named
    assert result_digest(named) == result_digest(plain)


def test_an_exposure_that_changes_inside_a_unit_moves_between_rows_of_the_unit():
    rng = np.random.default_rng(2)
    frame = clustered(2, clusters=20, size=12)
    frame["group"] = rng.choice(["a", "b"], len(frame))
    frame["y"] += 0.8 * (frame["group"] == "b")
    result = program_result(
        program(),
        survey_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        seed=1,
        permutation_k=50,
    )
    assert result["permutation_units"]["n_units"] == 20
    assert result["permutation_p"] <= 0.05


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


def test_few_units_still_compute_and_the_result_says_the_interval_is_unreliable():
    frame = clustered(5, clusters=12, icc=0.5)
    result = program_result(
        program(), survey_card(), frame, np.ones(len(frame), dtype=bool), seed=5, permutation_k=5
    )
    assert result["se_method"] == "cluster_cr1" and result["estimate"] is not None
    (count,) = [d for d in result["diagnostics"] if d["check"] == "few_clusters"]
    assert count["value"] == 12 and count["bad"]


def test_a_family_without_clustering_states_its_own_method():
    frame = clustered(6, clusters=30)
    result = program_result(
        program(family="mean_difference"),
        survey_card(),
        frame,
        np.ones(len(frame), dtype=bool),
        seed=6,
        permutation_k=5,
    )
    assert result["se_method"] == "model" and result["permutation_units"]["n_units"] == 30
