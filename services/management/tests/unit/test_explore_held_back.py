from types import SimpleNamespace

from management.explore import guard


def test_a_report_is_told_which_columns_it_cannot_read():
    version = SimpleNamespace(column_names=["hours", "score"], layout="table")
    tables = [{"name": "data"}]
    columns = guard.held_back([(version, None)], [SimpleNamespace(columns=["hours"])], tables)
    assert columns == ["score"] and tables[0]["hidden_columns"] == ["score"]
    said = guard.held_back_words(columns)
    assert "the column score" in said and "Never write that this column is missing" in said


def test_nothing_is_said_when_every_column_is_read():
    version = SimpleNamespace(column_names=["hours"], layout="table")
    tables = [{"name": "data"}]
    assert guard.held_back([(version, None)], [SimpleNamespace(columns=["hours"])], tables) == []
    assert "hidden_columns" not in tables[0] and guard.held_back_words([]) == ""
