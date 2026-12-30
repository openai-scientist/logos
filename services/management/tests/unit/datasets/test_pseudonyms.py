import io

import pandas as pd

from management.datasets.pseudonyms import Pseudonyms, told
from management.workspace.data.formulator import Table


def _read(**columns):
    frame = pd.DataFrame(columns)
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return Table(buffer.getvalue(), len(frame), list(frame.columns), "all", False)


def _frame(read):
    return pd.read_parquet(io.BytesIO(read.parquet))


def test_one_person_keeps_one_code_so_people_can_still_be_counted():
    read = Pseudonyms().table(_read(student_id=[1001, 1001, 1002], score=[50.0, 60.5, 70.0]), {})
    assert list(_frame(read)["student_id"]) == ["hidden-1", "hidden-1", "hidden-2"]
    assert list(_frame(read)["score"]) == [50.0, 60.5, 70.0]
    assert read.personal == ("student_id",)


def test_tables_read_together_can_still_be_joined():
    codes = Pseudonyms()
    left = _frame(codes.table(_read(student_id=[7, 8]), {}))
    # the same people, read as numbers with a gap
    right = _frame(codes.table(_read(student_id=[8.0, None, 7.0]), {}))
    assert list(left["student_id"]) == ["hidden-1", "hidden-2"]
    assert right["student_id"][0] == "hidden-2" and right["student_id"][2] == "hidden-1"
    assert pd.isna(right["student_id"][1])


def test_the_decision_of_a_person_wins_over_the_guess():
    read = _read(student_id=[1, 2], nickname=["Bo", "Mi"], contact=["a@example.com", "none"])
    coded = Pseudonyms().table(read, {"student_id": False, "nickname": True, "contact": False})
    assert coded.personal == ("nickname",)
    assert list(_frame(coded)["student_id"]) == [1, 2]
    assert list(_frame(coded)["contact"]) == ["a@example.com", "none"]


def test_only_the_personal_cells_of_a_text_column_are_hidden():
    coded = Pseudonyms().table(_read(note=["call a@example.com", "came late"]), {})
    assert list(_frame(coded)["note"]) == ["hidden-1", "came late"]


def test_large_amounts_are_not_taken_for_phone_numbers():
    read = _read(revenue=[1_200_000_000, 900], phone=[84912345678, 84912345679])
    coded = Pseudonyms().table(read, {})
    assert coded.personal == ("phone",)
    assert list(_frame(coded)["revenue"]) == [1_200_000_000, 900]


def test_a_table_without_personal_data_is_read_as_it_is():
    read = _read(hours=[1.5, 2.0], passed=[True, False])
    assert Pseudonyms().table(read, {}) is read


def test_the_explorer_is_told_only_when_something_is_hidden():
    assert told("How many?", []) == "How many?"
    assert "student_id" in told("How many?", ["student_id"])
