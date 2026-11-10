import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from logos_tables.screening.completeness import _score, little_statistic
from tests.screening_args import build

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)
AIR = pd.DataFrame(REFERENCE["airquality"]).astype(float)
MODEL = REFERENCE["missing_model"]
MODEL_TABLE = pd.DataFrame(MODEL["table"]).astype({"y": float, "x": float, "noise": float})


@pytest.fixture
def screening_args():
    return build


def hits(frame, call, check_id):
    answer = screening(frame, call)["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def skipped(frame, call, check_id):
    answer = screening(frame, call)["screening"]
    return [s for s in answer["not_applicable"] if s["check_id"] == check_id]


def test_little_matches_the_published_naniar_result_for_airquality():
    # https://naniar.njtierney.com/reference/mcar_test.html: 35.1, df 14, p 0.00142, 4 patterns
    statistic, df, p_value, patterns = little_statistic(AIR.to_numpy())
    assert round(statistic, 1) == 35.1
    assert df == 14
    assert p_value == pytest.approx(0.00142, abs=5e-6)
    assert patterns == 4


def test_little_is_a_finding_on_airquality_and_not_on_cells_missing_at_random(screening_args):
    call = screening_args(numeric=list(AIR.columns), mcar_alpha=0.01)
    [hit] = hits(AIR, call, "little_mcar")
    assert hit["columns"] == ["Ozone", "Solar.R"]
    assert hit["statistic"]["df"] == 14
    assert hit["counts"]["n_patterns"] == 4
    assert hit["severity"] == "major"
    rng = np.random.default_rng(11)
    values = rng.multivariate_normal([0, 0, 0], np.eye(3) + 0.3, size=1500)
    random = pd.DataFrame(values, columns=list("abc"))
    random.loc[rng.random(1500) < 0.2, "a"] = np.nan
    random.loc[rng.random(1500) < 0.2, "b"] = np.nan
    numeric = screening_args(numeric=list("abc"), mcar_alpha=0.01)
    assert hits(random, numeric, "little_mcar") == []
    # positive control: the same columns with the cells of "a" missing where "c" is large
    driven = random.assign(a=random["a"].where(random["c"] < 0.5))
    assert hits(driven, numeric, "little_mcar")


def test_little_says_why_it_cannot_judge_a_table(screening_args):
    full = pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0) ** 2})
    [skip] = skipped(full, screening_args(numeric=["a", "b"]), "little_mcar")
    assert skip["reason"] == "no_missing_pattern"
    rng = np.random.default_rng(2)
    copies = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    copies["c"] = copies["a"] + copies["b"]
    copies["d"] = copies["a"].where(rng.random(80) > 0.2)
    copies.loc[copies.index[:3], "b"] = np.nan
    [skip] = skipped(copies, screening_args(numeric=list("abcd")), "little_mcar")
    assert skip["reason"] == "not_estimable"


def test_too_few_columns_with_missing_cells_is_no_table_without_a_pattern(screening_args):
    rng = np.random.default_rng(4)
    one = pd.DataFrame({"a": rng.normal(size=200), "g": rng.choice(list("xyz"), 200)})
    one.loc[:59, "a"] = np.nan
    [skip] = skipped(one, screening_args(numeric=["a"]), "little_mcar")
    assert (skip["columns"], skip["reason"]) == (["a"], "too_few_columns")
    words = one.assign(a=rng.normal(size=200), g=one["g"].where(rng.random(200) > 0.3))
    [skip] = skipped(words, screening_args(numeric=["a"]), "little_mcar")
    assert (skip["columns"], skip["reason"]) == (["g"], "too_few_columns")
    full = one.assign(a=rng.normal(size=200))  # positive control: nothing is missing
    [skip] = skipped(full, screening_args(numeric=["a"]), "little_mcar")
    assert skip["reason"] == "no_missing_pattern"


def test_the_columns_with_missing_cells_past_the_limit_are_named_as_untested(screening_args):
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({c: rng.normal(size=400) for c in "abcde"})
    for column in "abcd":
        frame.loc[rng.random(400) < 0.2, column] = np.nan
    call = screening_args(numeric=list("abcde"), little_max_columns=2)
    assert {"check_id": "little_mcar", "columns": ["c", "d"], "reason": "too_many_columns"} in (
        screening(frame, call)["screening"]["not_applicable"]
    )
    wide = screening_args(numeric=list("abcde"), little_max_columns=4)
    assert not [s for s in skipped(frame, wide, "little_mcar") if s["reason"] == "too_many_columns"]


def test_a_missing_mask_with_no_column_to_test_it_against_is_named(screening_args):
    rng = np.random.default_rng(7)
    alone = pd.DataFrame({"a": rng.normal(size=300), "k": np.ones(300)})
    alone.loc[rng.random(300) < 0.3, "a"] = np.nan
    [skip] = skipped(alone, screening_args(numeric=["a", "k"]), "missing_model")
    assert (skip["columns"], skip["reason"]) == (["a"], "no_predictors")
    full = alone.assign(a=rng.normal(size=300))  # positive control: no mask, nothing to model
    assert skipped(full, screening_args(numeric=["a", "k"]), "missing_model") == []


def test_the_patterns_and_the_overlap_of_airquality_match_r(screening_args):
    call = screening_args(
        numeric=list(AIR.columns), min_cell=2, missing_pattern_share=0.01, co_missing_jaccard=0.01
    )
    [pattern] = hits(AIR, call, "missing_pattern")
    assert pattern["columns"] == ["Ozone", "Solar.R"]
    assert pattern["counts"] == {"n_pattern": REFERENCE["pattern_both"], "n_rows": 153}
    [pair] = hits(AIR, call, "co_missing")
    assert pair["columns"] == ["Ozone", "Solar.R"]
    assert pair["statistic"]["value"] == pytest.approx(REFERENCE["jaccard"], abs=1e-6)


def test_a_threshold_above_the_share_reports_no_pattern_or_pair(screening_args):
    call = screening_args(
        numeric=list(AIR.columns), min_cell=2, missing_pattern_share=0.5, co_missing_jaccard=0.5
    )
    assert hits(AIR, call, "missing_pattern") == []
    assert hits(AIR, call, "co_missing") == []


def _model_call(screening_args, **more):
    return screening_args(numeric=["y", "x", "noise"], **more)


def test_the_score_tests_match_rao_of_r():
    missing = MODEL_TABLE["y"].isna().to_numpy()
    numeric = _score(missing, MODEL_TABLE[["x"]])
    assert numeric[0] == pytest.approx(MODEL["rao_x"], rel=1e-6) and numeric[1] == 1
    dummies = pd.get_dummies(MODEL_TABLE["g"], dtype=float).iloc[:, 1:]
    categorical = _score(missing, dummies)
    assert categorical[0] == pytest.approx(MODEL["rao_g"], rel=1e-6) and categorical[1] == 2


def test_the_model_of_the_missing_indicator_matches_glm_of_r(screening_args):
    [hit] = hits(MODEL_TABLE, _model_call(screening_args), "missing_model")
    assert hit["columns"][0] == "y" and set(hit["columns"][1:]) == {"x", "g"}
    assert hit["statistic"]["value"] == pytest.approx(MODEL["auc"], abs=1e-5)
    assert hit["statistic"]["df"] == MODEL["df"]
    assert hit["statistic"]["p_value"] == pytest.approx(MODEL["p_value"], abs=1e-5)
    assert hit["counts"]["n_missing"] == MODEL["n_missing"]


def test_a_model_below_the_auc_floor_is_no_finding(screening_args):
    assert (
        hits(MODEL_TABLE, _model_call(screening_args, missing_model_auc=0.99), "missing_model")
        == []
    )


def test_cells_missing_at_random_give_no_model(screening_args):
    rng = np.random.default_rng(7)
    frame = MODEL_TABLE.assign(y=rng.normal(size=len(MODEL_TABLE)))
    frame.loc[rng.random(len(frame)) < 0.3, "y"] = np.nan
    assert hits(frame, _model_call(screening_args), "missing_model") == []


def test_the_values_of_an_outcome_explain_nothing_and_its_mask_can_be_explained(screening_args):
    rng = np.random.default_rng(9)
    n = 800
    y = rng.normal(size=n)
    x = rng.normal(size=n)
    frame = pd.DataFrame({"y": y, "x": x, "z": rng.normal(size=n)})
    frame.loc[y > 0.3, "z"] = np.nan  # z is missing where the outcome is large
    frame.loc[(x > 0.8) & (y < 0), "y"] = np.nan  # the outcome is missing where x is large
    numeric = ["y", "x", "z"]

    blind = hits(frame, screening_args(numeric=numeric, outcomes=["y"]), "missing_model")
    assert not any("y" in f["columns"][1:] for f in blind)
    assert any(f["columns"][0] == "y" and "x" in f["columns"][1:] for f in blind)

    # positive control: without the outcome rule the values of y do explain the cells of z
    open_view = hits(frame, screening_args(numeric=numeric), "missing_model")
    assert any(f["columns"][0] == "z" and "y" in f["columns"][1:] for f in open_view)


def test_the_answer_passes_the_output_firewall(screening_args):
    call = screening_args(
        numeric=list(AIR.columns),
        min_cell=2,
        mcar_alpha=0.01,
        missing_pattern_share=0.01,
        co_missing_jaccard=0.01,
    )
    answer = screened_call(AIR, "screening", call)
    assert answer == screening(AIR, call)
    assert {f["check_id"] for f in answer["screening"]["findings"]} >= {
        "little_mcar",
        "missing_pattern",
        "co_missing",
    }
