import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.collinearity import VIF_CAP
from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from logos_tables.screening.model import Hit, ScreeningArgs, Table
from logos_tables.screening.structure import cluster_icc, ks_two_sample
from tests.screening_args import build

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)["structure"]
CLUSTER = pd.DataFrame(REFERENCE["cluster"]["table"])
DRIFT = pd.DataFrame(REFERENCE["drift"]["table"])
LINEAR = pd.DataFrame(REFERENCE["linear"]["table"]).astype(float)
TREATED = pd.DataFrame(REFERENCE["positivity"]["table"]).astype(float)


def findings(frame, check_id, **more):
    answer = screening(frame, build(**more))["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def not_applicable(frame, check_id, **more):
    answer = screening(frame, build(**more))["screening"]
    return [s for s in answer["not_applicable"] if s["check_id"] == check_id]


def test_the_icc_of_a_column_repeated_within_units_matches_anova_in_r():
    numeric = ["clustered", "free", "attribute"]
    [hit] = findings(CLUSTER, "cluster_icc", numeric=numeric, identifiers=["unit"])
    assert hit["columns"] == ["unit", "clustered"]  # the attribute is one value per unit
    assert hit["statistic"]["value"] == pytest.approx(REFERENCE["cluster"]["icc"], abs=1e-6)
    assert hit["counts"] == {"n_units": 80, "n_rows": 400}


def test_a_threshold_above_the_icc_and_too_few_units_report_nothing():
    numeric = ["clustered", "free"]
    above = REFERENCE["cluster"]["icc"] + 0.01
    assert (
        findings(
            CLUSTER, "cluster_icc", numeric=numeric, identifiers=["unit"], cluster_icc_min=above
        )
        == []
    )
    assert (
        findings(
            CLUSTER, "cluster_icc", numeric=numeric, identifiers=["unit"], cluster_min_units=81
        )
        == []
    )


def test_a_wide_table_is_read_for_clusters_in_seconds():
    rng = np.random.default_rng(4)
    groups = {f"g{i}": rng.integers(0, 30, 20_000).astype(str) for i in range(40)}
    numbers = {f"n{i}": rng.normal(size=20_000) for i in range(60)}
    frame = pd.DataFrame({**groups, **numbers})
    args = ScreeningArgs.model_validate(build(numeric=list(numbers)))
    started = time.monotonic()
    found = cluster_icc(Table(frame, list(numbers), list(groups), args))
    assert time.monotonic() - started < 3
    assert not [item for item in found if isinstance(item, Hit)]  # nothing here repeats by group


def _schools(seed: int = 9) -> pd.DataFrame:
    """Pupils of 20 schools: the outcome and a text exposure follow the school, a number not."""
    rng = np.random.default_rng(seed)
    school = np.repeat([f"s{i}" for i in range(20)], 30)
    effect = np.repeat(rng.normal(0, 3, 20), 30)
    return pd.DataFrame(
        {
            "school": school,
            "score": effect + rng.normal(size=600),
            "track": np.where(effect + rng.normal(size=600) > 0, "a", "b"),
            "free": rng.normal(size=600),
        }
    )


def test_a_cluster_check_names_the_outcomes_and_categories_it_could_not_read():
    frame = _schools()
    numeric = ["score", "free"]
    seen = findings(frame, "cluster_icc", numeric=numeric)
    assert seen and seen[0]["columns"][:2] == ["school", "score"]  # positive control: read alone
    blind = dict(numeric=numeric, outcomes=["score"])
    assert findings(frame, "cluster_icc", **blind) == []
    (skipped,) = not_applicable(frame, "cluster_icc", **blind)
    assert skipped["columns"] == ["school", "score", "track"]
    assert skipped["reason"] == "not_read"


TRACK = [{"exposure": "track", "covariates": ["free"]}]


def test_a_cluster_check_reads_a_categorical_exposure_by_its_levels():
    blind = dict(numeric=["score", "free"], outcomes=["score"], positivity=TRACK)
    (hit,) = findings(_schools(), "cluster_icc", **blind)
    assert hit["columns"] == ["school", "track"]
    assert 0.1 <= hit["statistic"]["value"] < 1
    (skipped,) = not_applicable(_schools(), "cluster_icc", **blind)
    assert skipped["columns"] == ["school", "score"]  # only the outcome stays unread


def test_a_categorical_exposure_of_too_many_levels_is_named_as_not_read():
    frame = _schools().assign(track=[f"t{i % 40}" for i in range(600)])
    too_many = dict(numeric=["score", "free"], outcomes=["score"], positivity=TRACK, max_levels=30)
    assert findings(frame, "cluster_icc", **too_many) == []
    skips = not_applicable(frame, "cluster_icc", **too_many)
    assert "track" in next(s for s in skips if s["columns"][0] == "school")["columns"]


def test_a_cluster_check_groups_by_no_column_it_is_told_is_not_a_group():
    numeric = ["score", "free"]
    assert findings(_schools(), "cluster_icc", numeric=numeric)  # positive control
    outside = dict(numeric=numeric, not_groups=["school"])
    assert findings(_schools(), "cluster_icc", **outside) == []
    assert not_applicable(_schools(), "cluster_icc", **outside) == []


def test_a_table_with_no_grouping_column_skips_no_cluster_check():
    frame = _schools().drop(columns=["school"])
    assert not_applicable(frame, "cluster_icc", numeric=["score", "free"], outcomes=["score"]) == []


def test_the_skip_of_a_cluster_check_passes_the_firewall():
    blind = build(numeric=["score", "free"], outcomes=["score"])
    answer = screened_call(_schools(), "screening", blind)
    assert any(s["check_id"] == "cluster_icc" for s in answer["screening"]["not_applicable"])


def test_a_column_too_short_to_compare_its_ends_is_named_by_the_drift_check():
    short = DRIFT.iloc[:12]
    assert not_applicable(short, "drift", numeric=["stable", "shifted"]) == [
        {"check_id": "drift", "columns": ["stable", "shifted"], "reason": "too_few_rows"}
    ]
    assert not_applicable(DRIFT, "drift", numeric=["stable", "shifted"]) == []  # positive control


def test_the_ks_distance_and_p_value_match_r():
    held = DRIFT["shifted"].to_numpy(dtype=float)
    size = REFERENCE["drift"]["size"]
    distance, p_value = ks_two_sample(held[:size], held[-size:])
    assert distance == pytest.approx(REFERENCE["drift"]["ks_d"], abs=1e-9)
    assert p_value == pytest.approx(REFERENCE["drift"]["ks_p"], rel=1e-6)


def test_a_date_that_cannot_be_read_is_named_by_the_drift_check():
    frame = DRIFT.assign(date="not a date")
    assert not_applicable(frame, "drift", numeric=["stable", "shifted"], dates=["date"]) == [
        {"check_id": "drift", "columns": ["date"], "reason": "not_read"}
    ]
    assert (  # positive control: a date that parses
        not_applicable(DRIFT, "drift", numeric=["stable", "shifted"], dates=["date"]) == []
    )


def test_the_columns_a_linear_combination_cannot_use_are_named():
    frame = LINEAR.assign(flat=1.0, gappy=[*range(4), *[np.nan] * (len(LINEAR) - 4)])
    named = [{"check_id": "linear_combination", "columns": ["gappy"], "reason": "not_read"}]
    alone = ["a", "gappy", "flat"]
    assert not_applicable(frame[alone], "linear_combination", numeric=alone) == named
    assert not_applicable(frame, "linear_combination", numeric=["a", "b", "gappy"]) == named
    assert not_applicable(LINEAR, "linear_combination", numeric=["a", "b"]) == []  # control


def test_a_step_along_the_file_is_drift_and_stable_or_sorted_columns_are_not():
    numeric = ["stable", "shifted", "sorted", "by_date"]
    found = findings(DRIFT, "drift", numeric=numeric)
    assert [f["columns"] for f in found] == [["shifted"]]
    assert found[0]["statistic"]["value"] == pytest.approx(REFERENCE["drift"]["ks_d"], abs=1e-6)


def test_a_change_along_a_date_is_found_only_when_the_date_orders_the_rows():
    numeric = ["stable", "by_date"]
    assert findings(DRIFT, "drift", numeric=numeric) == []
    found = findings(DRIFT, "drift", numeric=numeric, dates=["date"])
    assert [f["columns"] for f in found] == [["by_date", "date"]]


def test_the_vif_of_a_near_combination_matches_r_and_an_exact_one_reaches_the_cap():
    numeric = ["a", "b", "near"]
    [hit] = findings(
        LINEAR, "linear_combination", numeric=numeric, linear_vif=REFERENCE["linear"]["vif"] - 1
    )
    assert "near" in hit["columns"]
    assert hit["statistic"]["value"] == pytest.approx(REFERENCE["linear"]["vif"], rel=1e-4)
    exact = LINEAR.assign(near=LINEAR["a"] + LINEAR["b"])
    [hit] = findings(exact, "linear_combination", numeric=numeric, linear_vif=VIF_CAP)
    assert set(hit["columns"]) == set(numeric)
    # positive control: two free columns reproduce nothing
    assert findings(LINEAR, "linear_combination", numeric=["a", "b"], linear_vif=10.0) == []


def test_too_few_complete_rows_is_a_reason():
    frame = pd.DataFrame({"a": [1.0, 2, 3, 4, 5], "b": [2.0, 1, 4, 3, 7], "c": [1.0, 0, 1, 5, 2]})
    [skip] = not_applicable(frame, "linear_combination", numeric=["a", "b", "c"], min_cell=9)
    assert skip["reason"] == "too_few_rows"


def pair(exposure, covariates):
    return {"exposure": exposure, "covariates": covariates}


def test_the_rows_outside_the_positivity_bound_match_glm_of_r():
    numeric = ["strong", "weak", "x"]
    [hit] = findings(TREATED, "positivity", numeric=numeric, positivity=[pair("strong", ["x"])])
    assert hit["columns"] == ["strong", "x"]
    assert hit["counts"]["n_outside"] == REFERENCE["positivity"]["outside"]
    assert hit["statistic"]["value"] == pytest.approx(REFERENCE["positivity"]["share"], abs=1e-6)
    # positive control: an exposure the covariate barely moves has every row inside
    assert findings(TREATED, "positivity", numeric=numeric, positivity=[pair("weak", ["x"])]) == []


def test_a_separated_exposure_is_a_finding_and_each_level_is_read():
    x = np.linspace(-3, 3, 300)
    frame = pd.DataFrame({"x": x, "dose": np.select([x < -1, x > 1], ["low", "high"], "mid")})
    [hit] = findings(frame, "positivity", numeric=["x"], positivity=[pair("dose", ["x"])])
    assert hit["statistic"]["value"] > 0.5


def _rare_exposure(rows: int = 1000, share: float = 0.03) -> pd.DataFrame:
    """An exposure that 3% of the rows have, and a covariate unrelated to it."""
    rng = np.random.default_rng(31)
    exposed = np.zeros(rows, dtype=bool)
    exposed[rng.choice(rows, int(rows * share), replace=False)] = True
    return pd.DataFrame({"x": rng.normal(size=rows), "dose": np.where(exposed, "high", "none")})


def test_a_rare_exposure_that_no_covariate_moves_is_not_a_finding():
    frame = _rare_exposure()
    assert findings(frame, "positivity", numeric=["x"], positivity=[pair("dose", ["x"])]) == []


def test_a_rare_exposure_set_by_a_covariate_is_a_finding():
    # positive control of the test above: the same 3% of rows, now the ones with the top values of x
    frame = _rare_exposure()
    top = frame["x"] >= frame["x"].nlargest(30).min()
    frame["dose"] = np.where(top, "high", "none")
    [hit] = findings(frame, "positivity", numeric=["x"], positivity=[pair("dose", ["x"])])
    assert hit["columns"] == ["dose", "x"] and hit["statistic"]["value"] > 0.5


def test_positivity_reads_no_outcome_and_says_so():
    numeric = ["strong", "x"]
    [skip] = not_applicable(
        TREATED,
        "positivity",
        numeric=numeric,
        outcomes=["strong"],
        positivity=[pair("strong", ["x"])],
    )
    assert skip["reason"] == "not_measured"
    [skip] = not_applicable(
        TREATED, "positivity", numeric=numeric, outcomes=["x"], positivity=[pair("strong", ["x"])]
    )
    assert skip["reason"] == "no_covariates"


def test_a_covariate_of_too_many_levels_for_the_positivity_model_is_named():
    rng = np.random.default_rng(12)
    frame = TREATED.assign(region=[f"r{i % 40}" for i in range(len(TREATED))])
    numeric = ["strong", "weak", "x"]
    found = not_applicable(
        frame, "positivity", numeric=numeric, positivity=[pair("weak", ["x", "region"])]
    )
    wide = {"check_id": "positivity", "columns": ["weak", "region"], "reason": "many_levels"}
    assert wide in found
    few = frame.assign(region=rng.choice(list("abc"), len(frame)))  # positive control: it is read
    assert (
        not_applicable(
            few, "positivity", numeric=numeric, positivity=[pair("weak", ["x", "region"])]
        )
        == []
    )


def test_an_unknown_column_of_a_positivity_pair_is_an_error():
    answer = screening(TREATED, build(numeric=["x"], positivity=[pair("zz", ["x"])]))
    assert "error" in answer


def test_the_answer_passes_the_output_firewall():
    args = build(numeric=["strong", "weak", "x"], positivity=[pair("strong", ["x"])])
    seen = screened_call(TREATED, "screening", args)
    assert seen == screening(TREATED, args)
    assert "positivity" in {f["check_id"] for f in seen["screening"]["findings"]}
