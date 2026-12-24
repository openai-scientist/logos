"""The report of a data Workspace: a number is looked up where its sentence says it was read, and
nowhere else."""

import random

from management.workspace import report

OVERVIEW = {
    "takeaways": [{"text": "month goes with y at 0.41", "rows_read": 320}],
    "columns": [{"name": "euribor3m"}, {"name": "month"}],
    "analyses": [
        {
            "key": "outcome_by_group", "n": 400, "comparisons": 12,
            "rows": [{"column": "month", "group": f"g{i}", "n": 20 + i, "value": i / 137}
                     for i in range(130)],
        }
    ],
}  # fmt: skip


def _source(i: int, field: str | None = "value") -> dict:
    where = {"column": "month", "group": f"g{i}"}
    return {"analysis": "outcome_by_group", "where": where} | ({"field": field} if field else {})


def _problems(text: str, *sources: dict) -> list:
    made = report.checked({"findings": [{"text": text, "from": list(sources)}]}, {}, OVERVIEW)
    return made["problems"]


def test_a_number_read_where_the_sentence_says_is_kept():
    assert not _problems("Where month is g50, y is yes in 36.5% of 70 rows.", _source(50, None))
    assert not _problems("Strength 0.41 for month.", {"takeaway": 0})
    assert not _problems("euribor3m is a rate.")


def test_a_number_from_elsewhere_or_from_nowhere_is_named_and_stops_nothing():
    # 0.7299 is a value of the analysis, but of another group
    [elsewhere] = _problems("Where month is g50 it is 0.7299.", _source(50))
    assert elsewhere["numbers"] == ["0.7299"] and elsewhere["at"] == "findings[0]"
    [bare] = _problems("It rose by 12%.")
    assert bare["why"] == "it names no source"
    [wrong] = _problems("It is 0.1.", {"analysis": "no_such"})
    assert "no_such" in wrong["why"]


def test_nearly_every_invented_number_is_caught():
    draw = random.Random(7)
    texts = [(f"It is {draw.random():.2f}.", draw.randrange(130)) for _ in range(300)]
    caught = sum(bool(_problems(t, _source(i))) for t, i in texts)
    assert caught / len(texts) > 0.95


DERIVED = {
    "takeaways": [],
    "columns": [],
    "objects": {"f1": {"columns": ["a", "b", "c", "d", "e", "f", "g"],
                       "statistics": {"largest": 4918.0, "smallest": 2.566}}},
    "comparisons": {"cells": {"a": 330, "b": 80, "c": 1731}},
    "analyses": [{"key": "plain", "n": 50, "columns": ["a", "b", "c"],
                  "rows": [{"pair": i, "extra": i / 100} for i in range(6)]}],
}  # fmt: skip


def _derived(text: str, *sources: dict) -> list:
    return report.checked({"findings": [{"text": text, "from": list(sources)}]}, {}, DERIVED)[
        "problems"
    ]


def test_a_number_worked_out_of_cells_is_kept_and_a_wrong_one_is_named():
    listed = {"object": "f1", "field": "columns", "count": True}
    assert not _derived("7 columns: a, b, c and 4 more.", listed)
    [wrong] = _derived("8 columns: a, b, c and 4 more.", listed)
    assert wrong["numbers"] == ["8"]
    [short] = _derived("7 columns: a, b, c and 5 more.", listed)
    assert short["numbers"] == ["5"]
    assert not _derived("A model on 3 columns.", {"analysis": "plain", "of": "columns", "count": 1})
    two = {"analysis": "plain", "where": {"extra": {">=": 0.04}}, "count": True}
    assert not _derived("2 pairs add more.", two) and _derived("3 pairs add more.", two)
    some = {"analysis": "plain", "where": {"pair": {"in": [1, 2]}, "extra": {"not_in": [0.02]}},
            "count": True}  # fmt: skip
    assert not _derived("1 pair.", some)
    cells = {"overview": "comparisons.cells", "field": ["a", "c"], "sum": True}
    assert not _derived("2,061 cells changed.", cells) and _derived("2,062 cells changed.", cells)
    ratio = {"ratio": [{"object": "f1", "field": "statistics.largest"},
                       {"object": "f1", "field": "statistics.smallest"}]}  # fmt: skip
    assert not _derived("1,917 times as wide.", ratio)
    assert _derived("1,918 times as wide.", ratio)


def test_a_source_that_points_at_a_whole_tree_checks_nothing_and_says_so():
    # 4918 and 0.03 are somewhere in the overview, but not at one place a source names
    for wide in ({"overview": ""}, {"overview": "analyses"}, {"analysis": "plain", "of": "rows"},
                 {"overview": "comparisons.cells"}):  # fmt: skip
        [named] = _derived("It is 4918 and 0.03.", wide)
        assert named["numbers"] == ["4918", "0.03"] and "too wide" in named["why"]
    # counted, a whole place is one number; a place that is one value is read as it is
    assert not _derived("3 kinds of cell.", {"overview": "comparisons.cells", "count": True})
    assert not _derived("330 cells.", {"overview": "comparisons.cells.a"})


def test_n_more_is_checked_against_a_count_only_and_names_of_its_own_clause():
    largest = {"object": "f1", "field": "statistics.largest"}  # 4918, no count
    [named] = _derived("a, b and 4916 more.", largest)
    assert named["numbers"] == ["4916"]
    listed = {"object": "f1", "field": "columns", "count": True}  # 7
    # the clause before the colon names no column: a, b, c and 4 more make the 7
    assert not _derived("Seen in the data, a model, a test: a, b, c and 4 more.", listed)
    assert _derived("Seen in the data, a model, a test: a, b and 4 more.", listed)
    # the words before the list are no name of it, commas or not
    assert not _derived("In the data, the columns include a, b, c and 4 more.", listed)


def test_a_number_inside_a_column_name_is_no_reason_to_pass_the_same_number_alone():
    assert not _problems("euribor3m moves first.")
    [alone] = _problems("It moves 3 times.", _source(50))
    assert alone["numbers"] == ["3"]


def test_rows_where_one_field_passes_another_are_counted():
    # pair i against extra i/100: pair is above extra in 5 of the 6 rows
    above = {"analysis": "plain", "where": {"pair": {">": {"field": "extra"}}}, "count": True}
    assert not _derived("Ahead in 5 of 6.", above, {"analysis": "plain", "count": True})
    assert _derived("Ahead in 4 of 6.", above, {"analysis": "plain", "count": True})


def test_a_list_cut_short_counts_only_its_own_names():
    listed = {"object": "f1", "field": "columns", "count": True}  # 7
    # nothing says where the list opens: the words before it could be a name, so N is named
    [unsure] = _derived("In this table, a, b and 4 more are kept.", listed)
    assert unsure["numbers"] == ["4"]
    for right in ("The columns are a, b and 5 more.", "The columns are a, b, and 5 more.",
                  "The columns are a and b and 5 more.",
                  "Kept (a, b, c, and 4 more)."):  # fmt: skip
        assert not _derived(right, listed), right
    assert _derived("The columns are a, b and 4 more.", listed)


def test_a_bound_that_names_no_field_matches_nothing_and_stops_nothing():
    odd = {"analysis": "plain", "where": {"extra": {">": {"value": 0}}}, "count": True}
    [named] = _derived("3 pairs.", odd)
    assert named["numbers"] == ["3"] and "names its field" in named["why"]


def test_adding_or_counting_what_holds_no_value_of_its_own_is_named():
    # a sum over mappings has no number to add: not 0
    [summed] = _derived("0 cells.", {"overview": "analyses", "sum": True})
    assert summed["numbers"] == ["0"] and "too wide" in summed["why"]
    # an object counted as a whole is one object, not its fields
    assert not _derived("1 finding.", {"object": "f1", "count": True})
    assert _derived("2 findings.", {"object": "f1", "count": True})


def test_the_n_of_a_list_cut_short_is_judged_as_the_rest_of_the_list_alone():
    listed = {"object": "f1", "field": "columns", "count": True}  # 7 columns
    # 2 is a number of the sources (a pair read), yet "2 more" after the three names says 5
    # columns: only the list's count may back it
    rows = {"analysis": "plain", "where": {"pair": 2}, "field": "pair"}
    assert not _derived("The columns are a, b, c and 4 more.", listed, rows)
    [named] = _derived("The columns are a, b, c and 2 more.", listed, rows)
    assert named["numbers"] == ["2"]
