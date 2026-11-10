import json

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall, TableRecipe

from logos_tables.masks import as_missing
from logos_tables.ops import OPS, answer, answer_calls, stored
from logos_tables.recipe import frame_hash
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.split import RESERVE, mask_digest, split_labels
from tests.screening_args import build

RANGE = {
    "id": "pay_range",
    "kind": "range",
    "columns": ["pay"],
    "params": {"min": 0, "max": 1000},
    "source_mark": "model",
}
CUT = {"kind": "set_invalid_missing", "column": "pay", "cites": "check:pay_range"}


@pytest.fixture
def raw():
    """A table as a CSV reader gives it: every cell text, empty cells and NA tokens as text."""
    n = 40
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "setting": ["Remote", "Office", "Hybrid", ""] * (n // 4),
            "pay": [str(100 + i * 10) if i % 9 else "99999" for i in range(n)],
            "years": [str(i % 7) for i in range(n)],
            "exp": [str(i % 7 + (1 if i % 5 else -1)) for i in range(n)],
            "sat": [str(i % 5) if i % 4 != 3 else "NA" for i in range(n)],
            "copy": [str(i % 5) if i % 4 != 3 else "NA" for i in range(n)],
            "quote": ["it’s fine", "it's fine"] * (n // 2),
        }
    )


def _calls() -> list[TableCall]:
    args = {
        "quality": {"min_cell": 5},
        "keys": {"columns": ["id", "absent"]},
        "hash": {},
        "missingness": {
            "numeric": ["pay", "years", "exp", "sat"],
            "high": 0.8,
            "low": 0.2,
            "min_cell": 5,
            "max_levels": 10,
        },
        "text_variants": {},
        "checks": {"checks": [RANGE]},
        "order_candidates": {
            "groups": {"years": ["years", "exp"]},
            "min_cell": 5,
            "violation_max": 0.3,
            "ordinal_max_levels": 3,
        },
        "recipe": {"steps": [{**CUT, "check_id": "pay_range"}], "checks": [RANGE]},
        "complete": {"groups": [["setting", "sat"], ["pay", "absent"]]},
        "leakage": {
            "outcome": "sat",
            "threshold": 0.95,
            "columns": ["setting", "pay", "copy", "absent"],
        },
        "overlap": {
            "column": "setting",
            "levels": ["Remote", "In person"],
            "numeric": False,
            "value_map": {"Office": "In person"},
        },
        "relations": {
            "columns": [
                {"name": "sat", "kind": "categorical"},
                {"name": "setting", "kind": "categorical", "levels": ["Remote", "Office"]},
            ],
            "related": ["sat", "setting"],
            "population": [{"variable": "years", "min": 0, "max": 5}],
            "min_cell": 5,
            "max_levels": 5,
        },
        "covariate_screen": {
            "exposure": {"name": "years", "kind": "numeric"},
            "candidates": [
                {"name": "exp", "kind": "numeric"},
                {"name": "setting", "kind": "categorical"},
            ],
            "min_cell": 5,
            "max_levels": 5,
        },
        "collinearity": {
            "exposure": {"name": "years", "kind": "numeric"},
            "covariates": [
                {"name": "exp", "kind": "numeric"},
                {"name": "setting", "kind": "categorical"},
            ],
            "min_cell": 5,
            "max_levels": 5,
        },
        "unit_icc": {
            "column": {"name": "years", "kind": "numeric"},
            "unit": "setting",
            "max_levels": 5,
        },
        "dominance": {
            "outcome": {"name": "sat", "kind": "numeric", "missing": ["NA"]},
            "blocks": [
                {"name": "time", "columns": [{"name": "years", "kind": "numeric"}]},
                {"name": "place", "columns": [{"name": "setting", "kind": "categorical"}]},
            ],
            "rows": {
                "seed_sha256": "ab" * 32,
                "fractions": {"exploration": 0.5, "confirmation": 0.5},
                "parts": ["exploration"],
            },
            "draws": 5,
        },
        "screening": build(numeric=["pay", "years", "exp", "sat"], identifiers=["id"]),
    }
    assert set(args) == set(OPS)  # every operation is exercised
    return [TableCall(op=op, args=a) for op, a in args.items()]


def test_every_answer_is_json_aggregates_of_the_table(raw):
    calls = _calls()
    answers = answer(raw, TableAsk(filename="t.csv", calls=calls))
    assert len(answers) == len(calls)
    by_op = {c.op: a for c, a in zip(calls, answers, strict=True)}
    json.dumps(answers, allow_nan=False)
    assert by_op["keys"]["keys"]["id"]["unique"] is True and "absent" not in by_op["keys"]["keys"]
    assert by_op["hash"]["rows"] == len(raw)
    assert by_op["checks"]["runs"]["pay_range"]["failing"] == 5
    assert by_op["complete"] == {"rows": 40, "complete": [30, 40]}
    assert by_op["text_variants"]["variants"][0]["columns"] == ["quote"]
    assert [f["column"] for f in by_op["leakage"]["flags"]] == ["copy"]
    # Remote and In person (Office mapped) of Remote, In person, Hybrid
    assert by_op["overlap"]["overlap"] == pytest.approx(0.6667)
    assert by_op["relations"]["n"] == 35 and by_op["relations"]["correlation"]["n_min"] > 0
    screen = by_op["covariate_screen"]["covariate_screen"]
    assert screen["exposure"] == "years"
    assert [t["column"] for t in screen["tests"]] + [s["column"] for s in screen["skipped"]] == [
        "exp",
        "setting",
    ]
    recipe = by_op["recipe"]
    assert recipe["hash"] == recipe["replayed_hash"] != by_op["hash"]["hash"]


def test_a_recipe_in_the_ask_cleans_the_table_before_every_call(raw):
    recipe = TableRecipe(steps=[{**CUT, "check_id": "pay_range"}], checks=[RANGE])
    call = TableCall(op="complete", args={"groups": [["pay"]]})
    (plain,) = answer(raw, TableAsk(filename="t.csv", calls=[call]))
    (clean,) = answer(raw, TableAsk(filename="t.csv", recipe=recipe, calls=[call]))
    assert plain["complete"] == [40] and clean["complete"] == [35]


def test_a_recipe_that_cannot_apply_answers_with_its_reason_and_no_value(raw):
    bad = TableRecipe(steps=[{**CUT, "check_id": "nope"}], checks=[RANGE])
    call = TableCall(op="hash", args={})
    (found,) = answer(raw, TableAsk(filename="t.csv", recipe=bad, calls=[call]))
    assert "nope" in found["error"]
    absent = TableCall(
        op="recipe",
        args={"steps": [{"kind": "cast", "column": "absent", "cites": "x", "type": "int"}]},
    )
    (failed,) = answer(raw, TableAsk(filename="t.csv", calls=[absent]))
    assert failed == {"error": "a step cannot be applied (KeyError)"}


def test_the_engine_and_a_runner_hash_the_same_table_alike(raw):
    """The engine stores the table as Parquet and reads it back; a runner reads the file. Both
    answer over ``stored``, so the hash does not depend on where the table lives."""
    engine = as_missing(pd.read_parquet(__import__("io").BytesIO(raw.to_parquet())))
    (here,) = answer_calls(engine, [TableCall(op="hash", args={})])
    (there,) = answer(raw, TableAsk(filename="t.csv", calls=[TableCall(op="hash", args={})]))
    assert here == there
    assert frame_hash(as_missing(stored(raw))) == here["hash"]


# -- numeric oddities of the missingness operation -----------------------------------------------


def _oddities(frame, numeric=None, **args):
    """The answer of the missingness operation over a typed table."""
    given = {
        "numeric": list(frame.columns) if numeric is None else numeric,
        "high": 0.8,
        "low": 0.2,
        "min_cell": 5,
        "max_levels": 5,
        **args,
    }
    (found,) = answer_calls(frame, [TableCall(op="missingness", args=given)])
    return found


def _normal(n=2000, seed=1):
    return pd.Series(np.random.default_rng(seed).normal(15, 3, n).round(1))


def test_an_impossible_code_that_many_rows_share_is_a_suspect_code():
    x = _normal()
    x[:30] = 999  # 1.5% of the rows
    found = _oddities(pd.DataFrame({"credits": x}))["suspect_codes"]
    assert found == [{"column": "credits", "value": 999.0, "negative": False, "n_rows": 30}]


def test_the_suspect_code_check_finds_a_negative_code_by_its_magnitude():
    x = _normal()
    x[:30] = -999
    (found,) = _oddities(pd.DataFrame({"credits": x}))["suspect_codes"]
    assert (found["value"], found["negative"]) == (999.0, True)


def test_a_heavy_tailed_column_with_no_repeated_value_has_no_suspect_code():
    x = pd.Series(np.random.default_rng(2).standard_cauchy(2000))
    assert _oddities(pd.DataFrame({"x": x}))["suspect_codes"] == []


def test_a_declared_missing_code_is_not_a_suspect_code():
    x = _normal()
    x[:30] = 999
    frame = pd.DataFrame({"credits": x})
    assert _oddities(frame, missing_codes={"credits": ["999"]})["suspect_codes"] == []


def test_a_column_whose_other_rows_are_constant_has_no_suspect_code():
    x = pd.Series([3.0] * 1970 + [999.0] * 30)
    assert _oddities(pd.DataFrame({"x": x}))["suspect_codes"] == []


def test_a_rounded_value_with_higher_values_above_it_is_not_a_suspect_code():
    rng = np.random.default_rng(3)
    pay = np.round(rng.lognormal(11, 1, 5000), -3)
    pay[:60], pay[60:90], pay[90:100] = 1_000_000.0, 2_000_000.0, 9_000_000.0
    pay[100] = 40_000_000.0
    assert _oddities(pd.DataFrame({"pay": pay}))["suspect_codes"] == []


def test_a_column_of_mostly_zeros_has_no_suspect_code():
    x = np.zeros(5000)
    x[:300], x[300:400] = 1.0, 2.0
    assert _oddities(pd.DataFrame({"x": x}))["suspect_codes"] == []


def test_a_code_under_the_row_floor_is_not_a_suspect_code():
    x = _normal()
    x[:4] = 999
    assert _oddities(pd.DataFrame({"x": x}))["suspect_codes"] == []


def test_a_suspect_code_under_min_cell_leaves_no_count():
    x = _normal(400)
    x[:6] = 999
    (found,) = _oddities(pd.DataFrame({"x": x}), min_cell=10)["suspect_codes"]
    assert found["n_rows"] is None


def test_a_column_that_follows_another_closely_is_a_near_copy():
    rng = np.random.default_rng(3)
    exam = pd.Series(rng.normal(60, 15, 500))
    frame = pd.DataFrame(
        {
            "exam": exam,
            "final": exam + rng.normal(0, 1.5, 500),
            "other": pd.Series(rng.normal(0, 1, 500)),
            "honest": exam * 0.7 + rng.normal(0, 15, 500),
        }
    )
    found = _oddities(frame)["near_copies"]
    assert found == {"pairs": [["exam", "final"]], "compared": 4, "limited": False}


def test_a_pair_of_identifiers_is_not_a_near_copy():
    ids = pd.Series(range(500), dtype=float)
    frame = pd.DataFrame({"a": ids, "b": ids * 2 + 1})
    assert _oddities(frame, identifiers=["a", "b"])["near_copies"]["pairs"] == []
    assert _oddities(frame)["near_copies"]["pairs"] == [["a", "b"]]


def test_a_pair_with_fewer_than_thirty_complete_rows_is_not_compared():
    x = pd.Series(np.arange(40, dtype=float))
    y = x.copy()
    y[:20] = np.nan
    assert _oddities(pd.DataFrame({"x": x, "y": y}))["near_copies"]["pairs"] == []


def test_more_numeric_columns_than_the_cap_record_the_limit():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({f"c{i}": rng.normal(size=100) for i in range(205)})
    found = _oddities(frame, max_columns=200)["near_copies"]
    assert (found["compared"], found["limited"]) == (200, True)


def _scales(factor, noise=2.0, n=60, seed=5):
    rng = np.random.default_rng(seed)
    base = rng.normal(70, noise * 5, 2 * n).clip(1)
    batch = ["old"] * n + ["new"] * n
    base[n:] = base[:n] / factor  # the same values in another unit
    return pd.DataFrame({"mid": base, "batch": batch})


def test_a_column_ten_times_smaller_in_one_group_is_a_scale_shift():
    (found,) = _oddities(_scales(10), numeric=["mid"])["scale_shifts"]
    assert found == {"column": "mid", "by": "batch", "levels": ["new"], "power": 10}


def test_an_honest_group_difference_in_location_is_not_a_scale_shift():
    rng = np.random.default_rng(6)
    frame = pd.DataFrame(
        {
            "x": np.r_[rng.normal(100, 5, 60), rng.normal(10, 5, 60)],
            "g": ["a"] * 60 + ["b"] * 60,
        }
    )
    assert _oddities(frame, numeric=["x"])["scale_shifts"] == []


def test_a_group_under_thirty_rows_is_not_compared_for_scale():
    assert _oddities(_scales(10, n=25), numeric=["mid"])["scale_shifts"] == []


def _months(factor, trend=0.0, shift=0.0, seed=7, rows=40, months=24):
    rng = np.random.default_rng(seed)
    month = np.repeat(np.arange(1, months + 1), rows)
    values = rng.normal(80, 12, len(month)) + shift * (month >= 13) + trend * month
    values = np.where(month >= 13, values * factor, values)
    return pd.DataFrame({"weight": values, "month": month})


def test_a_column_that_jumps_with_its_spread_from_one_month_on_is_a_unit_break():
    answer = _oddities(_months(2.2))
    assert answer["unit_breaks"] == [{"column": "weight", "by": "month", "cut": 13.0}]
    # the jump of 2.2 is no power of ten, so the scale shift rule cannot see it
    assert answer["scale_shifts"] == []


def test_a_column_of_negative_numbers_does_not_order_the_rows():
    frame = _months(2.2)
    frame["month"] -= 30
    assert _oddities(frame)["unit_breaks"] == []


def test_an_identifier_does_not_order_the_rows():
    assert _oddities(_months(2.2), identifiers=["month"])["unit_breaks"] == []


def test_a_steady_trend_is_not_a_unit_break():
    assert _oddities(_months(1.0, trend=4.0))["unit_breaks"] == []


def test_a_jump_of_the_median_alone_is_not_a_unit_break():
    assert _oddities(_months(1.0, shift=60.0))["unit_breaks"] == []


def test_a_ratio_of_five_is_not_a_scale_shift():
    assert _oddities(_scales(5), numeric=["mid"])["scale_shifts"] == []


def test_a_shared_negative_code_near_a_wide_column_is_a_suspect_code():
    rng = np.random.default_rng(8)
    rain = pd.Series([*rng.normal(870, 225, 780).clip(1).round(), *[-99.0] * 20])
    found = _oddities(pd.DataFrame({"rain": rain}))["suspect_codes"]
    assert [(f["column"], f["value"], f["negative"]) for f in found] == [("rain", 99.0, True)]


def test_two_shared_negative_codes_near_a_wide_column_are_both_suspect_codes():
    rng = np.random.default_rng(8)
    rain = pd.Series([*rng.normal(870, 225, 760).clip(1).round(), *[-99.0] * 20, *[-9.0] * 20])
    found = _oddities(pd.DataFrame({"rain": rain}))["suspect_codes"]
    assert sorted((f["value"], f["negative"]) for f in found) == [(9.0, True), (99.0, True)]


def test_a_small_scale_that_crosses_zero_has_no_negative_code():
    rng = np.random.default_rng(9)
    change = pd.Series(rng.integers(-2, 3, 800).astype(float))
    assert _oddities(pd.DataFrame({"change": change}))["suspect_codes"] == []


def test_a_column_that_crosses_zero_has_no_negative_code():
    rng = np.random.default_rng(9)
    change = pd.Series([*rng.normal(0, 20, 780).round(), *[-99.0] * 20])
    assert _oddities(pd.DataFrame({"change": change}))["suspect_codes"] == []


def test_a_code_in_a_column_where_half_the_rows_share_a_value_is_still_a_suspect_code():
    """The median absolute deviation is zero here, so the mean deviation tells the spread."""
    x = pd.Series([15.0] * 1000 + [18.0] * 600 + [12.0] * 300 + [21.0] * 70 + [999.0] * 30)
    found = _oddities(pd.DataFrame({"credits": x}))["suspect_codes"]
    assert [(f["column"], f["value"]) for f in found] == [("credits", 999.0)]


def test_complete_counts_the_parts_of_a_split_by_unit_and_a_missing_unit_column_is_an_error(raw):
    fractions = {"confirmation": 0.6, "reserve": 0.4}
    split = {"seed_sha256": "ab" * 32, "fractions": fractions, "unit_column": "years"}
    call = TableCall(op="complete", args={"groups": [["pay"]], "split": split})
    (found,) = answer(raw, TableAsk(filename="t.csv", calls=[call]))
    assert found["rows"] == 40 and found["complete"] == [40]
    assert set(found["parts"]) == {"confirmation", "reserve"} and sum(found["parts"].values()) == 40
    expected = split_labels(40, "ab" * 32, fractions, raw["years"])
    assert found["mask_digest"] == mask_digest(expected)
    assert found["parts"]["reserve"] == int((expected == RESERVE).sum())
    # Positive control: without the unit the digest is the row draw's, which differs.
    assert found["mask_digest"] != mask_digest(split_labels(40, "ab" * 32, fractions))
    absent = TableCall(
        op="complete", args={"groups": [["pay"]], "split": {**split, "unit_column": "school"}}
    )
    (failed,) = answer(raw, TableAsk(filename="t.csv", calls=[absent]))
    assert failed == {"error": UNKNOWN_COLUMN}
    (plain,) = answer(
        raw,
        TableAsk(filename="t.csv", calls=[TableCall(op="complete", args={"groups": [["pay"]]})]),
    )
    assert set(plain) == {"rows", "complete"}


def test_complete_counts_the_parts_of_a_split_by_row_and_keeps_copies_whole():
    rng = np.random.default_rng(4)
    base = pd.DataFrame({"x": rng.normal(size=600).round(4), "y": rng.integers(0, 90, 600)})
    frame = pd.concat([base, base.iloc[:40]], ignore_index=True)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    split = {"seed_sha256": "ab" * 32, "fractions": fractions}
    call = TableCall(op="complete", args={"groups": [["x"]], "split": split})
    (found,) = answer(frame, TableAsk(filename="t.csv", calls=[call]))
    assert found["overlap"] == {"units": 0, "copies": 0}
    labels = split_labels(len(frame), "ab" * 32, fractions, None, frame)
    assert found["mask_digest"] == mask_digest(labels)
    # Positive control: drawn row by row, the 40 pairs cross the parts and the digest differs.
    assert found["mask_digest"] != mask_digest(split_labels(len(frame), "ab" * 32, fractions))


def test_a_column_with_far_values_and_a_long_tail_is_an_extreme_in_the_answer():
    x = pd.Series(np.random.default_rng(3).lognormal(0, 2, 500))
    (found,) = _oddities(pd.DataFrame({"income": x}))["extremes"]
    assert found["column"] == "income"
    assert found["lopsided"] is True
    assert set(found) == {"column", "n_beyond", "skew", "negative", "lopsided"}


def test_the_extreme_settings_of_the_ask_reach_the_screening():
    x = pd.Series(np.random.default_rng(3).lognormal(0, 2, 500))
    frame = pd.DataFrame({"income": x})
    assert _oddities(frame, outlier_distance=1000.0, skew_max=1.0)["extremes"] == []


def test_a_symmetric_column_has_no_extremes_in_the_answer():
    assert _oddities(pd.DataFrame({"x": _normal()}))["extremes"] == []


def _words_table() -> pd.DataFrame:
    """sleep_disorder: None 600, Insomnia 200, Apnea 200. region: NA 300 of 1000 (North America).
    age: a number column with 60 NA cells."""
    disorder = ["None"] * 600 + ["Insomnia"] * 200 + ["Apnea"] * 200
    region = ["NA"] * 300 + ["EU"] * 400 + ["Asia"] * 300
    age = [str(20 + i % 40) for i in range(940)] + ["NA"] * 60
    return pd.DataFrame({"sleep_disorder": disorder, "region": region, "age": age})


def _words_ask(*steps: dict) -> TableAsk:
    recipe = TableRecipe(steps=list(steps)) if steps else None
    calls = [
        TableCall(op="quality", args={"min_cell": 5}),
        TableCall(op="complete", args={"groups": [["sleep_disorder"], ["region"], ["age"]]}),
    ]
    return TableAsk(filename="t.csv", recipe=recipe, calls=calls)


def test_a_word_that_many_text_rows_hold_is_reported_as_missing_and_a_number_column_is_not():
    (words, _) = answer(_words_table(), _words_ask())
    found = {(w["column"], w["levels"][0]): w["counts"]["n_rows"] for w in words["token_words"]}
    assert found == {("sleep_disorder", "None"): 600, ("region", "NA"): 300}
    assert all(w["kind"] == "token_as_missing" for w in words["token_words"])


def test_a_kept_word_stays_a_level_and_the_other_tokens_stay_missing():
    keep = {
        "kind": "keep_word_as_level",
        "column": "sleep_disorder",
        "cites": "x",
        "codes": ["None"],
    }
    plain = answer(_words_table(), _words_ask())
    kept = answer(_words_table(), _words_ask(keep))
    # before the answer 600 rows are missing; after it the three levels hold 1000 valid rows
    assert plain[1]["complete"] == [400, 700, 940]
    assert kept[1]["complete"] == [1000, 700, 940]
    # the word is no longer an anomaly; "NA" in region and in the number column are unchanged
    assert [w["column"] for w in kept[0]["token_words"]] == ["region"]


def test_a_number_column_with_na_cells_stays_missing_and_raises_nothing():
    table = pd.DataFrame({"age": [str(20 + i % 40) for i in range(940)] + ["NA"] * 60})
    ask = TableAsk(filename="t.csv", calls=[TableCall(op="quality", args={"min_cell": 5})])
    (words,) = answer(table, ask)
    assert words["token_words"] == []
    assert as_missing(table)["age"].isna().sum() == 60


def test_a_keep_step_without_a_word_cannot_apply():
    bad = {"kind": "keep_word_as_level", "column": "region", "cites": "x"}
    (found,) = answer(
        _words_table(),
        TableAsk(
            filename="t.csv",
            recipe=TableRecipe(steps=[bad]),
            calls=[TableCall(op="quality", args={"min_cell": 5})],
        ),
    )
    assert "names no word" in found["error"]


def _codes(values):
    return [
        (f["value"], f["negative"], f["n_rows"])
        for f in _oddities(pd.DataFrame({"x": values}))["suspect_codes"]
    ]


def test_a_nine_above_a_likert_scale_is_a_suspect_code():
    rng = np.random.default_rng(10)
    x = rng.integers(1, 6, 1000).astype(float)
    x[:10] = 9
    assert _codes(x) == [(9.0, False, 10)]


def test_a_ninety_nine_just_above_the_ages_is_a_suspect_code():
    rng = np.random.default_rng(11)
    x = rng.integers(18, 96, 1000).astype(float)
    x[:10] = 99
    assert _codes(x) == [(99.0, False, 10)]


def test_zeros_far_below_a_measure_are_a_suspect_code():
    x = np.random.default_rng(12).normal(120, 25, 1000).round()
    x[:8] = 0
    assert _codes(x) == [(0.0, False, 8)]


def test_a_nine_that_is_an_answer_inside_a_wider_scale_is_not_a_suspect_code():
    rng = np.random.default_rng(13)
    x = rng.integers(1, 11, 1000).astype(float)
    assert _codes(x) == []


def test_a_nine_pattern_under_the_row_floor_is_not_a_suspect_code():
    rng = np.random.default_rng(14)
    x = rng.integers(1, 6, 1000).astype(float)
    x[:4] = 9
    assert _codes(x) == []


def test_minus_one_on_a_scale_of_minus_one_to_one_is_an_answer_not_a_code():
    rng = np.random.default_rng(15)
    x = rng.choice([0.0, 1.0], 1000)
    x[:100] = -1
    assert _codes(x) == []
    # positive control: a -9 two steps of the grid below the scale is still a code
    x[:100] = -9
    assert _codes(x) == [(9.0, True, 100)]


def _numeric_overlap(mine: list[str], theirs: list[str]) -> float:
    call = TableCall(op="overlap", args={"column": "x", "levels": theirs, "numeric": True})
    return answer_calls(pd.DataFrame({"x": mine}), [call])[0]["overlap"]


def test_two_number_columns_overlap_by_how_much_of_each_range_the_other_covers():
    ages = [str(a) for a in range(18, 91)]
    assert _numeric_overlap(ages, [str(a) for a in range(20, 86)]) > 0.9
    # an age against an income: the ages sit inside the incomes' range, the incomes do not
    assert _numeric_overlap(ages, [str(n) for n in range(0, 200_000, 1000)]) < 0.01
    assert _numeric_overlap(ages, []) == 0.0
