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
    assert not _derived("7 columns, a and b among them.", listed)
    [wrong] = _derived("8 columns, a and b among them.", listed)
    assert wrong["numbers"] == ["8"]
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
