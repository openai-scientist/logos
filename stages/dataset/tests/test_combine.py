"""Several files make one table: stacked under the primary one, then joined to lookups by a key;
each combination that would change what the data mean is refused with its rule."""

from __future__ import annotations

import pandas as pd
import pytest

from logos_dataset.combine import SOURCE_COLUMN, CombineRefused, Part, combine
from logos_dataset.layers import frame_sha256
from logos_dataset.rebuild import table_bytes, table_from_bytes


def _visits() -> pd.DataFrame:
    return pd.DataFrame({"patient_id": [1, 2, 2, 9], "cost": [10.0, 20.0, 5.0, 7.0]})


def _patients() -> pd.DataFrame:
    return pd.DataFrame({"patient_id": ["1", "2", "3"], "age": [40, 51, 33]})


def test_a_lookup_adds_its_columns_to_every_row_and_counts_the_rows_without_a_match():
    table, report = combine(
        _visits(), "visits v1", [Part("lookup", "patients v1", _patients(), key="patient_id")]
    )
    assert list(table.columns) == ["patient_id", "cost", "age"]
    assert len(table) == 4 and table["age"].tolist()[:3] == [40, 51, 51]
    assert pd.isna(table["age"].iloc[3])
    (lookup,) = report["parts"]
    assert (lookup["matched_rows"], lookup["unmatched_rows"]) == (3, 1)
    assert lookup["columns_added"] == ["age"]


def test_stacked_files_add_rows_named_by_their_file_and_a_lookup_reaches_them():
    june = pd.DataFrame({"patient_id": [3], "cost": [1.5]})
    table, report = combine(
        _visits(),
        "May",
        [Part("lookup", "patients", _patients(), key="patient_id"), Part("stack", "June", june)],
    )
    assert table[SOURCE_COLUMN].tolist() == ["May"] * 4 + ["June"]
    assert table["age"].iloc[-1] == 33 and list(table.index) == list(range(5))
    assert report["rows"] == 5


def test_the_same_files_make_the_same_table():
    parts = [Part("lookup", "patients", _patients(), key="patient_id")]
    first, _ = combine(_visits(), "v", parts)
    again, _ = combine(_visits(), "v", [Part("lookup", "patients", _patients(), key="patient_id")])
    pd.testing.assert_frame_equal(first, again)


@pytest.mark.parametrize(
    ("parts", "reason"),
    [
        ([Part("stack", "x", pd.DataFrame({"patient_id": [1]}))], "stack_columns_differ"),
        (
            [Part("stack", "x", pd.DataFrame({"patient_id": [1], "cost": ["dear"]}))],
            "stack_types_differ",
        ),
        ([Part("lookup", "x", _patients(), key="nope")], "lookup_key_missing"),
        (
            [
                Part(
                    "lookup",
                    "x",
                    pd.DataFrame({"patient_id": [1, 1], "age": [3, 4]}),
                    key="patient_id",
                )
            ],
            "lookup_key_not_unique",
        ),
        (
            [Part("lookup", "x", pd.DataFrame({"patient_id": [1], "cost": [3]}), key="patient_id")],
            "column_clash",
        ),
    ],
)
def test_a_combination_that_would_change_the_data_is_refused_by_its_rule(parts, reason):
    with pytest.raises(CombineRefused) as refused:
        combine(_visits(), "v", parts)
    assert refused.value.reason == reason


def test_the_file_column_is_never_overwritten():
    taken = _visits().assign(**{SOURCE_COLUMN: "a"})
    with pytest.raises(CombineRefused) as refused:
        combine(taken, "v", [Part("stack", "w", taken.drop(columns=[SOURCE_COLUMN]))])
    assert refused.value.reason == "source_column_taken"


def test_a_combined_table_is_stored_and_read_back_unchanged():
    june = pd.DataFrame({"patient_id": [3], "cost": [1.5]})
    table, _ = combine(
        _visits(),
        "May",
        [Part("stack", "June", june), Part("lookup", "p", _patients(), key="patient_id")],
    )
    assert frame_sha256(table_from_bytes(table_bytes(table))) == frame_sha256(table)
