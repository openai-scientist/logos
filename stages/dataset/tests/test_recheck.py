"""A finding's own condition counted again: what verify credits as fixed."""

import pandas as pd

from logos_data.objects import Finding
from logos_dataset.recheck import recheck


def _finding(kind: str, columns: list[str], **statistics) -> Finding:
    return Finding(check=kind, check_version="1", kind=kind, columns=columns,
                   statistics=statistics, based_on=["v"])  # fmt: skip


def test_a_code_is_fixed_only_when_no_row_holds_it():
    code = _finding("end_code", ["pdays"], value=999.0)
    assert recheck(pd.DataFrame({"pdays": [999, 3, 999]}), code) == 2
    assert recheck(pd.DataFrame({"pdays": [None, 3, None]}), code) == 0
    # an Arrow-backed column after a recode reads the same
    assert recheck(pd.DataFrame({"pdays": pd.Series([999, 3], dtype="int64[pyarrow]")}), code) == 1
    # a dropped column holds the code no more
    assert recheck(pd.DataFrame({"other": [999]}), code) == 0


def test_a_unit_the_agent_recorded_without_its_bound_is_not_counted():
    # a live study recorded one, and verify stopped at it
    assert recheck(pd.DataFrame({"price": [5.0, 500.0]}), _finding("unit_scale", ["price"])) is None


def test_a_missing_word_is_counted_after_strip_and_case():
    word = _finding("missing_word", ["job"], words=["unknown"])
    assert recheck(pd.DataFrame({"job": ["admin", " Unknown ", "unknown"]}), word) == 2
    assert recheck(pd.DataFrame({"job": ["admin", None, None]}), word) == 0


def test_duplicates_are_counted_only_while_every_compared_column_is_there():
    twins = _finding("exact_duplicates", ["a", "b"])
    frame = pd.DataFrame({"a": [1, 1, 2, 2], "b": [5, 5, 6, 7]})
    assert recheck(frame, twins) == 1
    assert recheck(frame.drop_duplicates(), twins) == 0
    # without b, rows that differed collide: the old comparison cannot be made again
    assert recheck(frame[["a"]], twins) is None


def test_a_declared_code_is_counted_as_its_source_declares_it():
    coded = _finding("missing_word", ["age"], words=["97..99"], basis="declared")
    assert recheck(pd.DataFrame({"age": [30, 98, 99]}), coded) == 2


def test_a_kind_with_no_count_or_no_word_of_what_it_counted_is_not_rechecked():
    assert recheck(pd.DataFrame({"x": [1]}), _finding("drift", ["x"])) is None
    assert recheck(pd.DataFrame({"x": [1]}), _finding("end_code", ["x"])) is None
