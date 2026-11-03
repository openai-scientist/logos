import json

import numpy as np
import pandas as pd
import pytest

from logos_tables import relations as module
from logos_tables.relations import (
    MIN_QUANTILE_ROWS,
    TOO_FEW_ROWS,
    UNKNOWN_COLUMN,
    RelationsArgs,
    _correlation,
    _numeric,
    relations,
)
from logos_tables.split import CONFIRMATION, EXPLORATION, PART_NAMES, RESERVE, split_labels


@pytest.fixture(autouse=True)
def few_rows(monkeypatch):
    """Lets the small hand-checked tables below release quantiles; the tests of the threshold
    put its real value back."""
    monkeypatch.setattr(module, "MIN_QUANTILE_ROWS", 1)


@pytest.fixture
def real_threshold(monkeypatch):
    monkeypatch.setattr(module, "MIN_QUANTILE_ROWS", MIN_QUANTILE_ROWS)


def num(name):
    return {"name": name, "kind": "numeric"}


def cat(name, levels=()):
    return {"name": name, "kind": "categorical", "levels": list(levels)}


def args(columns, **more):
    return {"columns": columns, "min_cell": 3, "max_levels": 5, **more}


def test_a_numeric_column_leaves_99_quantiles_a_mean_and_no_extreme():
    frame = pd.DataFrame({"x": [str(v) for v in range(1, 201)]})
    out = relations(frame, args([num("x")]))
    column = out["columns"]["x"]
    assert out["n"] == out["complete"] == 200
    assert column["quantiles"]["levels"][0] == 0.01 and column["quantiles"]["levels"][-1] == 0.99
    values = column["quantiles"]["values"]
    assert len(values) == 99 and values == sorted(values)
    assert values[0] > 1 and values[-1] < 200  # neither the smallest nor the largest value
    assert column["mean"] == 100 and column["integer"] is True
    assert column["n_missing"] == 0
    assert "min" not in column and "max" not in column


def test_a_fraction_makes_a_column_not_integer_and_text_counts_as_missing():
    frame = pd.DataFrame({"x": ["1.5", "2", "3", "4", "n/a", None]})
    column = relations(frame, args([num("x")]))["columns"]["x"]
    assert column["integer"] is False and column["n_missing"] == 2


def test_a_numeric_column_with_fewer_values_than_the_threshold_shows_no_summary(real_threshold):
    # the call itself refuses such a column; this guard is reached by the column summary alone
    out = _numeric(pd.Series([1.0, 2.0, None, None]))
    assert out["quantiles"] is None and out["mean"] is None and out["sd"] is None
    assert out["n_missing"] == 2 and out["integer"] is True


def test_a_level_under_min_cell_is_merged_and_has_no_label():
    frame = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 4 + ["rare"] * 2 + ["scarce"] * 2})
    out = relations(frame, args([cat("g")]))
    column = out["columns"]["g"]
    assert column["levels"] == [{"label": "a", "count": 6}, {"label": "b", "count": 4}]
    assert column["merged"] == {"levels": 2, "count": 4}
    assert "rare" not in json.dumps(out) and "scarce" not in json.dumps(out)


def test_merged_levels_show_their_count_once_it_reaches_min_cell():
    frame = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 3 + ["c"] * 2 + ["d"] * 2})
    column = relations(frame, args([cat("g")], max_levels=2))["columns"]["g"]
    assert [x["label"] for x in column["levels"]] == ["a", "b"]
    assert column["merged"] == {"levels": 2, "count": 4}
    few = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 3 + ["c", "d"]})
    column = relations(few, args([cat("g")]))["columns"]["g"]
    assert column["levels"] == [{"label": "a", "count": 6}]  # b joined the two single rows
    assert column["merged"] == {"levels": 3, "count": 5}
    assert relations(frame.iloc[:9], args([cat("g")]))["columns"]["g"]["merged"] is None


def test_given_levels_come_first_and_the_rest_by_descending_count():
    frame = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 5 + ["c"] * 4 + ["rare"] * 1})
    column = relations(frame, args([cat("g", ["c", "z", "rare"])]))["columns"]["g"]
    # z has no row: listed with 0; rare has one row: merged, and a (3, the smallest shown) joins it
    assert column["levels"] == [
        {"label": "c", "count": 4},
        {"label": "z", "count": 0},
        {"label": "b", "count": 5},
    ]
    assert column["merged"] == {"levels": 2, "count": 4}


def test_population_levels_and_bounds_filter_rows_and_need_not_be_asked_columns():
    frame = pd.DataFrame(
        {
            "x": [str(i) for i in range(20)],
            "grp": ["u", "v"] * 10,
            "age": [str(a) for a in range(21, 40)] + ["old"],
        }
    )
    base = args([num("x")])
    by_level = relations(frame, base | {"population": [{"variable": "grp", "levels": ["u"]}]})
    assert by_level["n"] == 10
    bounded = relations(frame, base | {"population": [{"variable": "age", "min": 25, "max": 30}]})
    assert bounded["n"] == 6  # both ends included
    both = relations(
        frame,
        base
        | {
            "population": [
                {"variable": "grp", "levels": ["u"]},
                {"variable": "age", "min": 25, "max": 30},
            ]
        },
    )
    assert both["n"] == 3
    assert "grp" not in both["columns"] and "age" not in both["columns"]
    open_end = relations(frame, base | {"population": [{"variable": "age", "min": 30}]})
    assert open_end["n"] == 10  # "old" is not a number and fails


def test_complete_counts_rows_with_every_asked_cell_filled():
    frame = pd.DataFrame(
        {
            "x": ["1", "2", "3", "4", "5", "bad", None, "8"],
            "g": ["a", "a", None, "b", "b", "b", "a", "a"],
        }
    )
    out = relations(frame, args([num("x"), cat("g")], min_cell=2))
    assert out["n"] == 8 and out["complete"] == 5


def test_spearman_matches_a_hand_computed_value_and_keeps_its_sign():
    # ranks differ by -1, 1, -1, 1, 0: rho = 1 - 6 * 4 / (5 * 24) = 0.8
    frame = pd.DataFrame(
        {"a": [1, 2, 3, 4, 5], "b": [2, 1, 4, 3, 5], "c": [5, 4, 3, 2, 1], "d": [1, 1, 1, 1, 1]}
    ).astype(str)
    cols = [num("a"), num("b"), num("c"), num("d")]
    out = relations(frame, args(cols, related=["a", "b", "c"]))
    corr = out["correlation"]
    assert corr["columns"] == ["a", "b", "c"] and corr["method"] == "spearman"
    assert corr["matrix"][0] == [1.0, 0.8, -1.0]
    assert corr["matrix"][1][0] == 0.8 and corr["matrix"][2][0] == -1.0
    assert corr["matrix"][1][2] == -0.8 and corr["n_min"] == 5
    constant = relations(frame, args(cols, related=["a", "d"]))["correlation"]["matrix"]
    assert constant == [[1.0, None], [None, 1.0]]


def test_a_categorical_column_is_coded_by_the_given_level_order():
    levels = ["low", "mid", "high"]
    rank = {"low": 1, "mid": 2, "high": 3}
    shuffled = ["mid", "high", "low", "mid", "low", "high", "mid", "high", "low"]
    frame = pd.DataFrame({"s": shuffled, "v": [str(rank[x]) for x in shuffled]})
    ordered = relations(frame, args([cat("s", levels), num("v")], related=["s", "v"]))
    assert ordered["correlation"]["matrix"][0][1] == 1.0
    flipped = relations(frame, args([cat("s", levels[::-1]), num("v")], related=["s", "v"]))
    assert flipped["correlation"]["matrix"][0][1] == -1.0


def test_merged_levels_share_one_code_after_the_shown_ones():
    # a, b shown (codes 0, 1); c and d (two rows each) merged into code 2 although v differs
    frame = pd.DataFrame(
        {
            "s": ["a"] * 3 + ["b"] * 3 + ["c", "c", "d", "d"],
            "v": ["1"] * 3 + ["2"] * 3 + ["3", "4", "3", "4"],
        }
    )
    out = relations(frame, args([cat("s", ["a", "b"]), num("v")], related=["s", "v"]))
    ranks_s = pd.Series([0, 0, 0, 1, 1, 1, 2, 2, 2, 2]).rank()
    ranks_v = pd.Series([1, 1, 1, 2, 2, 2, 3, 4, 3, 4]).rank()
    assert out["correlation"]["matrix"][0][1] == round(float(ranks_s.corr(ranks_v)), 6)


def test_a_pair_with_fewer_rows_than_min_cell_has_no_correlation():
    both = pd.Series([1.0, 2.0, 3.0, None])
    coded = {"a": both, "b": both[::-1].reset_index(drop=True), "c": pd.Series([1.0, 2, 3, 4])}
    a = RelationsArgs(columns=[], min_cell=4, max_levels=2)
    matrix = _correlation(coded, ["a", "c"], a)["matrix"]
    assert matrix == [[1.0, None], [None, 1.0]]  # 3 shared rows < 4
    assert _correlation(coded, ["a", "c"], a)["n_min"] == 3
    low = RelationsArgs(columns=[], min_cell=3, max_levels=2)
    assert _correlation(coded, ["a", "c"], low)["matrix"] == [[1.0, 1.0], [1.0, 1.0]]


def test_the_matrix_has_every_pair_when_all_columns_are_filled():
    frame = pd.DataFrame(
        {
            "a": [str(i) for i in range(8)],
            "b": [str(i % 3) for i in range(8)],
            "c": [str(i % 5) for i in range(8)],
        }
    )
    out = relations(frame, args([num("a"), num("b"), num("c")], related=["a", "b", "c"]))
    assert all(v is not None for row in out["correlation"]["matrix"] for v in row)
    assert out["correlation"]["n_min"] == 8


def test_unknown_columns_and_a_related_column_not_asked_answer_the_fixed_error():
    frame = pd.DataFrame({"x": range(10), "y": range(10)})
    missing = {"error": UNKNOWN_COLUMN}
    assert relations(frame, args([num("nope")])) == missing
    assert relations(frame, args([num("x")], related=["nope"])) == missing
    assert relations(frame, args([num("x")], related=["y"])) == missing
    pop = {"population": [{"variable": "nope", "levels": ["a"]}]}
    assert relations(frame, args([num("x")]) | pop) == missing


def test_a_population_or_complete_set_under_min_cell_answers_the_fixed_error():
    frame = pd.DataFrame({"x": range(10), "g": ["a"] * 2 + ["b"] * 8})
    small = {"population": [{"variable": "g", "levels": ["a"]}]}
    assert relations(frame, args([num("x")]) | small) == {"error": TOO_FEW_ROWS}
    sparse = pd.DataFrame({"x": ["1", "2"] + [None] * 8, "y": [None] * 8 + ["1", "2"]})
    assert relations(sparse, args([num("x"), num("y")])) == {"error": TOO_FEW_ROWS}


def test_the_same_input_gives_the_identical_answer():
    frame = pd.DataFrame({"x": [str(i * 7 % 11) for i in range(60)], "g": ["a", "b", "c"] * 20})
    request = args([num("x"), cat("g")], related=["x", "g"])
    first = relations(frame, request)
    assert json.dumps(first) == json.dumps(relations(frame.copy(), request))


def test_a_merged_group_below_min_cell_takes_the_smallest_shown_level():
    # counts 3 and 2 with min_cell 3: the 2 alone would be the rows left over from n; it is
    # released only together with the smallest shown level, whose name goes with it
    frame = pd.DataFrame({"g": ["a"] * 5 + ["b"] * 3 + ["c"] * 2})
    column = relations(frame, args([cat("g")]))["columns"]["g"]
    assert column["levels"] == [{"label": "a", "count": 5}]
    assert column["merged"] == {"levels": 2, "count": 5}
    left = len(frame) - column["n_missing"] - sum(x["count"] for x in column["levels"])
    assert left == column["merged"]["count"] == 5


def test_a_group_of_two_among_seven_rows_cannot_be_recovered_from_n():
    frame = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 2 + ["c"] * 2})
    column = relations(frame, args([cat("g")]))["columns"]["g"]
    assert column["levels"] == [{"label": "a", "count": 3}]
    assert column["merged"] == {"levels": 2, "count": 4}
    assert 2 not in {column["merged"]["count"], *(x["count"] for x in column["levels"])}


def test_fewer_numeric_values_than_the_threshold_answer_the_fixed_error(real_threshold):
    just_under = pd.DataFrame({"x": [str(i) for i in range(MIN_QUANTILE_ROWS - 1)]})
    assert relations(just_under, args([num("x")])) == {"error": TOO_FEW_ROWS}
    enough = pd.DataFrame({"x": [str(i) for i in range(MIN_QUANTILE_ROWS)]})
    assert relations(enough, args([num("x")]))["columns"]["x"]["quantiles"] is not None
    gaps = pd.DataFrame({"x": [str(i) for i in range(MIN_QUANTILE_ROWS)]})
    gaps.loc[0, "x"] = None
    assert relations(gaps, args([num("x")])) == {"error": TOO_FEW_ROWS}  # 99 filled values


def test_the_outer_quantiles_are_neither_the_minimum_nor_the_maximum_at_the_threshold(
    real_threshold,
):
    rng = np.random.default_rng(7)
    for trial in range(20):
        values = rng.normal(size=MIN_QUANTILE_ROWS + trial)
        out = relations(pd.DataFrame({"x": values.astype(str)}), args([num("x")]))
        points = out["columns"]["x"]["quantiles"]["values"]
        assert points[0] > round(values.min(), 5) and points[-1] < round(values.max(), 5)
        assert points[0] != values.min() and points[-1] != values.max()


def test_population_levels_match_number_text_and_a_cast_float_column():
    frame = pd.DataFrame(
        {"x": [str(i) for i in range(10)], "sex": [1.0, 2.0] * 5, "tag": [" u", "v "] * 5}
    )
    base = args([num("x")])
    by_number = relations(frame, base | {"population": [{"variable": "sex", "levels": ["1"]}]})
    assert by_number["n"] == 5
    by_alias = relations(frame, base | {"population": [{"variable": "sex", "levels": ["2.0"]}]})
    assert by_alias["n"] == 5
    text = relations(frame, base | {"population": [{"variable": "tag", "levels": ["u"]}]})
    assert text["n"] == 5  # cells are stripped


def test_missing_codes_count_as_missing_not_as_values():
    frame = pd.DataFrame(
        {"x": ["1", "2", "-99", "4", "5", "6"], "g": ["a", "a", "-99", "b", "b", "b"]}
    )
    columns = [
        {"name": "x", "kind": "numeric", "missing": [-99]},
        {"name": "g", "kind": "categorical", "missing": ["-99"]},
    ]
    out = relations(frame, args(columns, min_cell=2))
    assert out["columns"]["x"]["n_missing"] == 1 and out["columns"]["x"]["mean"] == 3.6
    assert out["columns"]["g"]["n_missing"] == 1
    assert [x["label"] for x in out["columns"]["g"]["levels"]] == ["b", "a"]
    assert out["n"] == 6 and out["complete"] == 5
    cast = pd.DataFrame({"x": [1.0, 2.0, -99.0, 4.0]})
    assert (
        relations(cast, args([{**num("x"), "missing": [-99]}], min_cell=2))["columns"]["x"][
            "n_missing"
        ]
        == 1
    )


def test_at_the_threshold_the_minimum_cannot_be_solved_from_the_quantiles_and_the_mean(
    real_threshold,
):
    n = MIN_QUANTILE_ROWS
    values = 100 + np.random.default_rng(3).normal(size=n)
    column = relations(pd.DataFrame({"x": values.astype(str)}), args([num("x")]))["columns"]["x"]
    assert column["mean"] == float(f"{values.mean():.3g}")
    rows = []
    for level in column["quantiles"]["levels"]:
        position = level * (n - 1)
        low = int(position)
        row = np.zeros(n)
        row[low], row[low + 1] = 1 - (position - low), position - low
        rows.append(row)
    rows.append(np.full(n, 1 / n))
    released = [*column["quantiles"]["values"], column["mean"]]
    solved = np.linalg.lstsq(np.array(rows), np.array(released), rcond=None)[0]
    assert abs(solved.min() - values.min()) > 0.01


SHA = "ab" * 32
FRACTIONS = {"exploration": 0.2, "confirmation": 0.6, "reserve": 0.2}


def parts_frame(n=2000):
    """A column whose cell tells the part of the split its row belongs to."""
    labels = split_labels(n, SHA, FRACTIONS)
    names = np.array([PART_NAMES[c] for c in labels], dtype=object)
    return pd.DataFrame({"part": names, "x": np.arange(n).astype(str)}), labels


def rows(*parts):
    return {"seed_sha256": SHA, "fractions": FRACTIONS, "parts": list(parts)}


def test_rows_limit_the_answer_to_the_named_parts():
    frame, labels = parts_frame()
    asked = args([cat("part"), num("x")], min_cell=2)
    everything = relations(frame, asked)
    assert everything["n"] == len(frame)  # positive control: without rows every row counts
    kept = relations(frame, {**asked, "rows": rows("exploration", "reserve")})
    assert kept["n"] == int((labels != CONFIRMATION).sum())
    shown = {x["label"]: x["count"] for x in kept["columns"]["part"]["levels"]}
    assert shown == {
        "exploration": int((labels == EXPLORATION).sum()),
        "reserve": int((labels == RESERVE).sum()),
    }
    assert "merged" in kept["columns"]["part"] and kept["columns"]["part"]["merged"] is None


def test_rows_are_chosen_before_the_population_filter():
    frame, labels = parts_frame()
    population = [{"variable": "part", "levels": ["confirmation"]}]
    asked = args([num("x")], min_cell=2, population=population)
    assert relations(frame, asked)["n"] == int((labels == CONFIRMATION).sum())
    assert relations(frame, {**asked, "rows": rows("reserve")}) == {"error": TOO_FEW_ROWS}


def test_rows_name_only_the_parts_of_the_split():
    frame, _ = parts_frame()
    with pytest.raises(ValueError):
        relations(frame, {**args([num("x")]), "rows": rows("everything")})


def test_rows_of_a_split_by_unit_keep_every_unit_in_one_part():
    n = 2000
    frame = pd.DataFrame({"id": np.repeat(np.arange(n // 2), 2), "x": np.arange(n).astype(str)})
    labels = split_labels(n, SHA, FRACTIONS, frame["id"])
    asked = args([num("x")], min_cell=2)
    by_row = relations(frame, {**asked, "rows": rows("exploration")})  # no unit: the row draw
    kept = relations(frame, {**asked, "rows": {**rows("exploration"), "unit_column": "id"}})
    assert kept["n"] == int((labels == EXPLORATION).sum())
    assert kept["n"] != by_row["n"]  # positive control: the unit changes which rows are read
    with pytest.raises(ValueError, match="by unit"):
        relations(frame, {**asked, "rows": {**rows("exploration"), "unit_column": "school"}})


def test_complete_within_counts_the_complete_rows_a_filter_keeps_and_nothing_else():
    frame = pd.DataFrame(
        {
            "status": ["Employed"] * 60 + ["Student"] * 40,
            "pay": [*range(60), *[None] * 40],
        }
    )
    columns = [
        {"name": "status", "kind": "categorical", "levels": [], "missing": []},
        {"name": "pay", "kind": "numeric", "levels": [], "missing": []},
    ]
    args = {"columns": columns, "related": [], "min_cell": 5, "max_levels": 10}
    employed = [{"variable": "status", "levels": ["Employed"], "min": None, "max": None}]
    student = [{"variable": "status", "levels": ["Student"], "min": None, "max": None}]
    plain = relations(frame, args)
    assert "complete_within" not in plain  # positive control below
    counted = relations(frame, {**args, "complete_within": employed})
    assert counted["complete_within"] == 60
    assert counted["columns"] == plain["columns"] and counted["complete"] == plain["complete"]
    assert relations(frame, {**args, "complete_within": student}) == {"error": TOO_FEW_ROWS}
