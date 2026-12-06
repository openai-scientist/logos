import time

import numpy as np
import pandas as pd
import pytest

from logos_execution.data import results
from logos_execution.data.results import program_result, same_rows_body
from logos_execution.data.subgroups import unit_codes, unit_column
from tests.data.builders import card, clustered, program, survey, survey_card, variable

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


def _dropped_group_frame():
    """Two populations of 96 rows, a and b equally in each. In p the means are 0 (a) and -1 (b); in
    q they are 0 and +4, and q has no ``age``. The noise is orthogonal to the group and to ``age``,
    so every cell mean and the effect of ``age`` are exact."""
    rows = []
    for population, b_mean in (("p", -1.0), ("q", 4.0)):
        for group, mean in (("a", 0.0), ("b", b_mean)):
            for i in range(48):
                noise = 0.5 if (i // 4) % 2 == 0 else -0.5
                age = float(i % 4) if population == "p" else np.nan
                rows.append({"group": group, "age": age, "y": mean + noise})
    return pd.DataFrame(rows)


def test_a_covariate_with_missing_values_that_drops_a_group_splits_the_change_by_closed_form():
    frame = _dropped_group_frame()
    keep = np.ones(len(frame), dtype=bool)
    main = program()
    fork = program("H1-fork", covariates=["age"])
    seen = program_result(fork, survey_card(), frame, keep, seed=1, permutation_k=0, kind="fork")
    found = same_rows_body(main, fork, survey_card(), frame, keep, 1, seen)
    # main: (0 + 1.5) mean of b minus the mean of a = 1.5; on the p rows alone it is -1
    assert found["main"]["value"] == pytest.approx(1.5)
    assert found["main_on_fork_rows"]["value"] == pytest.approx(-1.0)
    assert (found["main"]["n_used"], found["main_on_fork_rows"]["n_used"]) == (192, 96)
    # the sign flips already on the same rows; the model adds nothing
    assert found["sign_changes_with_rows"] is True
    assert found["from_rows"] == pytest.approx(-2.5)
    assert found["from_model"] == pytest.approx(0.0, abs=1e-9)
    # control: a fork on the same rows has nothing to split
    assert same_rows_body(main, main, survey_card(), frame, keep, 1, found_of(main, frame)) is None


def found_of(main, frame):
    keep = np.ones(len(frame), dtype=bool)
    return program_result(main, survey_card(), frame, keep, seed=1, permutation_k=0, kind="fork")


def _two_covariate_card():
    return card(
        variable("group", 0, "nominal", ("a", "b")),
        variable("c1", 1, "scale"),
        variable("c2", 2, "scale"),
        variable("y", 3, "scale"),
        variable("z", 4, "scale"),
    )


def test_two_different_sets_of_rows_of_one_size_are_split_and_a_changed_outcome_is_a_gap():
    rng = np.random.default_rng(2)
    n = 200
    frame = pd.DataFrame(
        {
            "group": np.where(np.arange(n) % 2, "b", "a"),
            "c1": rng.normal(size=n),
            "c2": rng.normal(size=n),
            "y": rng.normal(size=n) + 3.0 * (np.arange(n) < 40) * (np.arange(n) % 2),
            "z": rng.normal(size=n),
        }
    )
    frame.loc[:39, "c1"] = np.nan  # the main program loses rows 0-39 ...
    frame.loc[160:, "c2"] = np.nan  # ... the fork loses rows 160-199: forty rows each
    keep = np.ones(n, dtype=bool)
    main = program(covariates=["c1"])
    fork = program("H1-fork", covariates=["c2"])
    seen = program_result(
        fork, _two_covariate_card(), frame, keep, seed=1, permutation_k=0, kind="fork"
    )
    found = same_rows_body(main, fork, _two_covariate_card(), frame, keep, 1, seen)
    assert found["main"]["n_used"] == seen["n_used"] == 160
    assert found["status"] == "done"  # equal counts, different rows: still split
    assert found["from_rows"] != 0
    assert found["from_model_is"] == "model"
    # a fork that changes the outcome has no meaningful split
    other = program("H1-fork", covariates=["c2"], outcome=["z"])
    gap = same_rows_body(main, other, _two_covariate_card(), frame, keep, 1, seen)
    assert gap["status"] == "gap" and "outcome" in gap["gap"]
