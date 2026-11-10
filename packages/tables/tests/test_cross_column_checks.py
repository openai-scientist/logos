"""Check kinds that state a rule between columns: each counts the rows it can judge and fails only
the rows that break the rule."""

import pandas as pd

from logos_tables.checks import DataCheck, failing_mask, run_check


def _run(frame: pd.DataFrame, kind: str, columns: list[str], **params):
    return run_check(frame, DataCheck(id="c", kind=kind, columns=columns, params=params))


def test_date_order_fails_a_row_whose_first_date_is_later():
    frame = pd.DataFrame(
        {
            "start": ["2020-01-01", "2020-06-01", "2021-03-01", None, "not a date"],
            "end": ["2020-02-01", "2020-05-01", "2021-03-01", "2021-01-01", "2021-01-01"],
        }
    )
    run = _run(frame, "date_order", ["start", "end"])
    assert (run.rows_checked, run.failing, run.status) == (3, 1, "fail")


def test_sum_equals_reads_only_rows_with_every_part_and_allows_its_tolerance():
    frame = pd.DataFrame(
        {
            "total": [100.0, 100.0, 100.0, 100.0, None],
            "a": [60.0, 60.0, 60.0, None, 1.0],
            "b": [40.0, 40.5, 50.0, 40.0, 1.0],
        }
    )
    exact = _run(frame, "sum_equals", ["total", "a", "b"])
    assert (exact.rows_checked, exact.failing) == (3, 2)
    loose = _run(frame, "sum_equals", ["total", "a", "b"], tolerance=0.01)
    assert (loose.rows_checked, loose.failing) == (3, 1)


def test_not_asked_fails_only_a_filled_cell_at_a_level_that_was_not_asked():
    frame = pd.DataFrame(
        {
            "job": ["Student", "Student", "Student", "Employed", "Employed", None],
            "pay": [None, None, 5, 7, None, 3],
        }
    )
    run = _run(frame, "not_asked", ["job", "pay"], levels=["Student"])
    assert (run.rows_checked, run.failing) == (3, 1)


def test_not_asked_reads_only_whether_the_cell_is_empty():
    answers = pd.DataFrame({"job": ["Student"] * 2, "pay": [1, 999_999]})
    words = pd.DataFrame({"job": ["Student"] * 2, "pay": ["x", "y"]})
    check = DataCheck(
        id="c", kind="not_asked", columns=["job", "pay"], params={"levels": ["Student"]}
    )
    assert failing_mask(answers, check).tolist() == failing_mask(words, check).tolist()


def test_conditional_levels_fails_another_value_under_the_condition_only():
    frame = pd.DataFrame(
        {
            "job": ["Student", "Student", "Student", "Employed", "Student"],
            "degree": ["None", "PhD", None, "PhD", "None"],
        }
    )
    run = _run(frame, "conditional_levels", ["job", "degree"], when=["Student"], allowed=["None"])
    assert (run.rows_checked, run.failing) == (3, 1)


def test_conditional_max_fails_a_value_above_the_limit_of_its_level():
    frame = pd.DataFrame(
        {
            "years": [3, 20, 5, 60, None],
            "age": ["18-24", "18-24", "25-34", "65+", "18-24"],
        }
    )
    run = _run(frame, "conditional_max", ["years", "age"], limits=[["18-24", 10], ["25-34", 20]])
    assert (run.rows_checked, run.failing) == (3, 1)  # the open top band has no limit
