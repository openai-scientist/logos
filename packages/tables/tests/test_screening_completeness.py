import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from logos_tables.screening.completeness import _read, _scored_all, little_statistic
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


def test_a_text_column_or_an_outcome_with_empty_cells_is_named_as_not_read_by_little(
    screening_args,
):
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=300),
            "b": rng.normal(size=300),
            "g": rng.choice(list("xyz"), 300),
            "y": rng.normal(size=300),
        }
    )
    frame["g"] = frame["g"].where(rng.random(300) > 0.3)
    frame["y"] = frame["y"].where(rng.random(300) > 0.3)
    call = screening_args(numeric=["a", "b", "y"], outcomes=["y"])
    assert {"check_id": "little_mcar", "columns": ["g", "y"], "reason": "not_read"} in skipped(
        frame, call, "little_mcar"
    )
    full = frame.assign(g="x", y=1.0)  # positive control: every column it cannot read is filled
    assert [s["reason"] for s in skipped(full, call, "little_mcar")] == ["no_missing_pattern"]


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


def test_the_models_of_several_columns_answer_the_same_with_threads(screening_args):
    rng = np.random.default_rng(23)
    frame = pd.DataFrame({c: rng.normal(size=600) for c in "abcd"})
    for column in "abc":
        frame.loc[frame["d"] + 0.3 * rng.normal(size=600) > 0.3, column] = np.nan
    numeric = list("abcd")
    alone = hits(frame, screening_args(numeric=numeric, threads=1), "missing_model")
    assert len(alone) == 3  # control: each column has a model that finds its missing rows
    assert hits(frame, screening_args(numeric=numeric, threads=4), "missing_model") == alone


def test_a_mask_with_too_few_filled_rows_and_the_predictors_past_the_limit_are_named(
    screening_args,
):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({c: rng.normal(size=300) for c in "abcd"})
    frame.loc[rng.random(300) < 0.3, "a"] = np.nan
    frame.loc[3:, "d"] = np.nan  # three filled rows, below the minimum cell
    call = screening_args(numeric=list("abcd"), max_columns=3)
    found = skipped(frame, call, "missing_model")
    assert {"check_id": "missing_model", "columns": ["d"], "reason": "too_few_rows"} in found
    assert {"check_id": "missing_model", "columns": ["d"], "reason": "too_many_columns"} in found
    wide = screening_args(numeric=list("abc"))  # positive control: no thin mask, no column past it
    assert skipped(frame[list("abc")], wide, "missing_model") == []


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


def _blocks(*gaps: tuple[str, range]) -> pd.DataFrame:
    """A table of 200 rows in which each named column is empty on its range of rows."""
    frame = pd.DataFrame({"full": np.arange(200, dtype=float)})
    for name, rows in gaps:
        frame[name] = np.arange(200, dtype=float)
        frame.loc[list(rows), name] = np.nan
    return frame


def _co_missing_call(screening_args, frame, jaccard=0.5):
    numeric = list(frame.columns)
    return screening_args(numeric=numeric, min_cell=5, co_missing_jaccard=jaccard)


def test_columns_empty_on_the_same_rows_are_one_finding(screening_args):
    frame = _blocks(("a", range(50)), ("b", range(50)), ("c", range(50)), ("d", range(50)))
    [group] = hits(frame, _co_missing_call(screening_args, frame), "co_missing")
    assert group["columns"] == ["a", "b", "c", "d"]
    assert group["counts"] == {"n_both": 50, "n_either": 50}
    assert group["statistic"] == {"name": "jaccard", "value": 1.0}


def test_two_blocks_of_columns_are_two_findings(screening_args):
    late = range(100, 140)
    frame = _blocks(("a", range(40)), ("b", range(40)), ("c", late), ("d", late))
    found = hits(frame, _co_missing_call(screening_args, frame), "co_missing")
    assert [f["columns"] for f in found] == [["a", "b"], ["c", "d"]]


def test_a_block_states_all_its_rows_and_its_weakest_link(screening_args):
    # every two columns overlap by at least 0.6, and the first and last by the least of them
    frame = _blocks(("a", range(80)), ("b", range(10, 90)), ("c", range(20, 100)))
    [group] = hits(frame, _co_missing_call(screening_args, frame, jaccard=0.6), "co_missing")
    assert group["columns"] == ["a", "b", "c"]
    assert group["counts"] == {"n_both": 60, "n_either": 100}
    assert group["statistic"]["value"] == pytest.approx(60 / 100, abs=1e-6)
    above = _co_missing_call(screening_args, frame, jaccard=0.75)
    assert len(hits(frame, above, "co_missing")) == 1  # positive control: the weakest pair leaves
    assert hits(frame, above, "co_missing")[0]["columns"] != ["a", "b", "c"]


def test_a_chain_whose_ends_share_few_rows_is_not_one_block(screening_args):
    # a shares 40 rows with b and b shares 40 with c, but a and c share only 20
    frame = _blocks(("a", range(60)), ("b", range(20, 80)), ("c", range(40, 100)))
    [group] = hits(frame, _co_missing_call(screening_args, frame), "co_missing")
    assert len(group["columns"]) == 2
    assert group["statistic"]["value"] == pytest.approx(40 / 80, abs=1e-6)


def test_a_column_that_bridges_two_blocks_does_not_merge_them(screening_args):
    # e overlaps each block by exactly the limit, and the two blocks share no row: a chain of links
    # would make one group of five columns
    frame = _blocks(
        ("a", range(60)), ("b", range(60)), ("c", range(60, 120)), ("d", range(60, 120)),
        ("e", range(120)),
    )  # fmt: skip
    found = hits(frame, _co_missing_call(screening_args, frame), "co_missing")
    assert len(found) == 2
    together = [set(f["columns"]) for f in found]
    assert not any({"a", "c"} <= group for group in together)
    assert any({"a", "b"} <= group for group in together)  # positive control: a block stays whole
    assert any({"c", "d"} <= group for group in together)


def _model_call(screening_args, **more):
    return screening_args(numeric=["y", "x", "noise"], **more)


def _score(missing, cells):
    return _scored_all(missing.reshape(-1, 1), *_read(cells))[0]


def test_the_score_tests_match_rao_of_r():
    missing = MODEL_TABLE["y"].isna().to_numpy()
    numeric = _score(missing, MODEL_TABLE[["x"]])
    assert numeric[0] == pytest.approx(MODEL["rao_x"], rel=1e-6) and numeric[1] == 1
    dummies = pd.get_dummies(MODEL_TABLE["g"], dtype=float).iloc[:, 1:]
    categorical = _score(missing, dummies)
    assert categorical[0] == pytest.approx(MODEL["rao_g"], rel=1e-6) and categorical[1] == 2


def test_scoring_many_masks_at_once_gives_what_scoring_each_gives():
    rng = np.random.default_rng(2)
    masks = rng.random((60, 3)) < [0.2, 0.5, 0.9]
    masks[:, 2] = False  # a mask with no missing cell has no test
    for cells in (
        MODEL_TABLE[["x"]].head(60),
        pd.get_dummies(MODEL_TABLE["g"].head(60), dtype=float).iloc[:, 1:],
    ):
        keep, held = _read(cells)
        together = _scored_all(masks, keep, held)
        assert together[2] is None
        alone = [_scored_all(masks[:, [k]], keep, held)[0] for k in (0, 1)]
        assert [t[1] for t in together[:2]] == [t[1] for t in alone]
        assert [t[0] for t in together[:2]] == pytest.approx([t[0] for t in alone], rel=1e-12)
        assert all(t is not None for t in together[:2])  # positive control: the masks do score


def test_the_score_is_taken_over_the_rows_the_predictor_fills():
    rng = np.random.default_rng(5)
    masks = rng.random((200, 2)) < [0.3, 0.6]
    number = pd.DataFrame({"x": rng.normal(size=200)})
    number.loc[::4, "x"] = np.nan
    groups = pd.Series(rng.choice(list("abc"), 200))
    dummies = pd.get_dummies(groups, dtype=float).iloc[:, 1:].copy()
    dummies.loc[::5] = np.nan
    for cells in (number, dummies):
        keep, held = _read(cells)
        assert 0 < keep.sum() < 200  # control: some rows are not filled in the predictor
        scored = _scored_all(masks, keep, held)
        for k in (0, 1):
            seen = masks[keep, k]
            if held.shape[1] == 1:
                expected = keep.sum() * np.corrcoef(held[:, 0], seen)[0, 1] ** 2
            else:
                level = held @ np.arange(1, held.shape[1] + 1)
                expected = chi2_contingency(pd.crosstab(level, seen), correction=False)[0]
            assert scored[k][0] == pytest.approx(expected, rel=1e-9)
            assert scored[k][1] == held.shape[1]


def test_a_mask_or_a_predictor_with_nothing_to_compare_has_no_test():
    rng = np.random.default_rng(6)
    rows = np.arange(60)
    # the predictor fills the first thirty rows, where the last mask is missing everywhere
    keep = rows < 30
    masks = np.column_stack(
        [rng.random(60) < 0.5, np.ones(60, bool), np.zeros(60, bool), rows < 40]
    )
    number = np.arange(60.0).reshape(-1, 1)[keep]
    assert [s is None for s in _scored_all(masks, keep, number)] == [False, True, True, True]
    constant = np.full((30, 1), 3.0)
    assert _scored_all(masks, keep, constant) == [None] * 4
    two = pd.get_dummies(pd.Series(np.tile(["a", "b"], 15)), dtype=float).to_numpy()
    assert _scored_all(masks, keep, two) == [None] * 4  # a level that no row holds
    three = pd.get_dummies(pd.Series(np.tile(list("abc"), 10)), dtype=float).iloc[:, 1:]
    assert _scored_all(masks, keep, three.to_numpy())[0] is not None  # control: every level held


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


def test_little_statistic_keeps_the_values_it_had_before_its_index_grids_were_built_once():
    from logos_tables.screening.completeness import little_statistic

    rng = np.random.default_rng(7)
    x = rng.normal(size=(400, 6))
    x[rng.random((400, 6)) < 0.15] = np.nan
    statistic, df, p, patterns = little_statistic(x)
    # the numbers the code gave before the grids were cached: the output is bit for bit the same
    assert (statistic, df, p, patterns) == (115.11299724831592, 120, 0.6089731650463178, 33)
