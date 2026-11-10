import pandas as pd

from logos_tables.checks import (
    DataCheck,
    compile_dictionary,
    order_candidates,
    run_check,
)


def test_range_reports_below_and_above():
    frame = pd.DataFrame({"pay": [500, 1000, 5000, 2_000_000, None, "n/a"]})
    check = DataCheck(id="r", kind="range", columns=["pay"], params={"min": 1000, "max": 1_000_000})
    run = run_check(frame, check)
    assert (run.rows_checked, run.failing, run.below, run.above) == (4, 2, 1, 1)
    assert run.status == "fail"


def test_not_greater_coerces_text_codes():
    frame = pd.DataFrame({"a": [5, 2, "Less than 1 year", 9], "b": [3, 2, 4, None]})
    run = run_check(frame, DataCheck(id="g", kind="not_greater", columns=["a", "b"]))
    assert (run.rows_checked, run.failing) == (2, 1)


def test_a_level_written_as_a_float_is_the_listed_whole_number():
    frame = pd.DataFrame({"s": [1.0, 2.0, 7.0, None], "t": ["1", "2.0", "x", "2.5"]})
    numbers = DataCheck(id="l", kind="levels", columns=["s"], params={"allowed": ["1", "2"]})
    assert run_check(frame, numbers).failing == 1  # 7.0 alone; a missing cell is no failure
    words = DataCheck(id="w", kind="levels", columns=["t"], params={"allowed": [1, 2, "x"]})
    assert run_check(frame, words).failing == 1  # 2.5 is no whole number


def test_levels_unique_not_missing():
    frame = pd.DataFrame({"s": ["a", "b", "z", None], "k": [1, 1, 2, None]})
    levels = DataCheck(id="l", kind="levels", columns=["s"], params={"allowed": ["a", "b"]})
    assert run_check(frame, levels).failing == 1
    assert run_check(frame, DataCheck(id="u", kind="unique", columns=["k"])).failing == 1
    missing = DataCheck(id="m", kind="not_missing", columns=["s"])
    run = run_check(frame, missing)
    assert (run.rows_checked, run.failing) == (4, 1)
    assert run_check(frame.dropna(), missing).status == "pass"


def test_a_levels_check_with_a_delimiter_reads_each_answer_of_a_cell():
    frame = pd.DataFrame({"tools": ["A;B", "B", "A;C", " A ; B ", None]})
    params = {"allowed": ["A", "B"], "delimiter": ";"}
    each = DataCheck(id="e", kind="levels", columns=["tools"], params=params)
    run = run_check(frame, each)
    assert (run.rows_checked, run.failing) == (4, 1)  # only A;C holds an answer not allowed
    # control: without the delimiter the whole cell is one level, and every combination fails
    whole = DataCheck(id="w", kind="levels", columns=["tools"], params={"allowed": ["A", "B"]})
    assert run_check(frame, whole).failing == 3


def test_compile_dictionary_one_check_per_rule():
    checks = compile_dictionary(
        [
            {"column": "age", "min": 0, "max": 120, "source_mark": "codebook p2"},
            {"column": "sex", "levels": ["f", "m"]},
            {"column": "id", "unique": True},
            {"column": "note"},
        ]
    )
    assert [(c.kind, c.columns) for c in checks] == [
        ("range", ["age"]),
        ("levels", ["sex"]),
        ("unique", ["id"]),
    ]
    assert checks[0].params == {"min": 0, "max": 120}
    assert checks[0].source_mark == "codebook p2"


def test_order_candidates_flag_a_near_ordered_pair_and_not_a_mixed_one():
    frame = pd.DataFrame(
        {
            "work": [1, 2, 3, 4, 5, 6, 7, 8, 9, 20] * 10,  # 10 of 100 above "code"
            "code": [2, 3, 4, 5, 6, 7, 8, 9, 10, 1] * 10,
            "noise": [5, 1, 9, 2, 8, 3, 7, 4, 6, 5] * 10,
        }
    )
    found = order_candidates(frame, {"years": ["work", "code", "noise"]}, 5, 0.15, 3)
    assert found == [{"lo": "work", "hi": "code", "rows": 100, "violations": 10}]
    assert order_candidates(frame, {"years": ["work", "code"]}, 5, 0.05, 3) == []
    assert order_candidates(frame, {"years": ["work", "code"]}, 101, 0.15, 3) == []  # too few rows
    assert order_candidates(frame, {"years": ["work", "code"]}, 5, 0.15, 10) == []  # few levels


def test_a_pair_that_is_always_ordered_or_text_cells_with_numbers_are_handled():
    frame = pd.DataFrame({"a": ["1", "2", "3", None], "b": ["2", "3", "4", "5"]})
    assert order_candidates(frame, {"u": ["a", "b"]}, 3, 0.15, 1) == []  # no violation at all
