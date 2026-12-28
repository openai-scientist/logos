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


def test_duplicates_are_counted_only_while_every_compared_column_is_there():
    twins = _finding("exact_duplicates", ["a", "b"])
    frame = pd.DataFrame({"a": [1, 1, 2, 2], "b": [5, 5, 6, 7]})
    assert recheck(frame, twins) == 1
    assert recheck(frame.drop_duplicates(), twins) == 0
    # without b, rows that differed collide: the old comparison cannot be made again
    assert recheck(frame[["a"]], twins) is None
