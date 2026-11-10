"""The tools that write one entry per column or per check take a list: one call covers a whole
item, each entry is judged alone, and the approval question shows one line per entry."""

from __future__ import annotations

import pytest
from logos_engine.harness import HarnessTool

from logos_dataset import items
from logos_dataset.tools import dataset_tools
from logos_dataset.workspace import dictionary_of
from tests.support import call, prepared

WIDTH = 25
NAMES = [f"v{i:02d}" for i in range(WIDTH - 1)]


def wide_csv() -> bytes:
    lines = [",".join(["RowId", *NAMES])]
    for r in range(1, 201):
        lines.append(",".join([str(r), *(str((r * (c + 3)) % 90 + 5) for c in range(WIDTH - 1))]))
    return "\n".join(lines).encode()


@pytest.fixture
def wide(tmp_path):
    return prepared(tmp_path, validation=False, primary=wide_csv())


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def row_of(ws, column: str) -> dict:
    return next(r for r in dictionary_of(ws) if r["column"] == column)


def tool(name: str) -> HarnessTool:
    return next(t for t in dataset_tools() if t.tool.name == name)


def question(name: str, **args) -> str:
    """The text the researcher reads for this call."""
    held = tool(name)
    assert held.describe is not None
    return held.describe(held.tool.args(**args))


def test_a_table_of_25_columns_gets_a_green_dictionary_and_green_data_checks_in_one_call_each(wide):
    ctx, ws = wide
    assert len(dictionary_of(ws)) == WIDTH
    rows = [
        {
            "column": "RowId",
            "meaning": "row number",
            "role": "other",
            "type": "string",
            "time_axis": "before",
        },
        *(
            {
                "column": n,
                "meaning": f"score {n}",
                "role": "covariate",
                "unit": "points",
                "time_axis": "unknown",
            }
            for n in NAMES
        ),
    ]
    written = call(ctx, ws, "set_dictionary_row", rows=rows)
    assert written["ok"] and not written["refused"] and len(written["accepted"]) == WIDTH
    assert items.check_dictionary(ws).ok, items.check_dictionary(ws).reason
    checks = [
        {
            "kind": "range",
            "columns": [n],
            "params": {"min": 0, "max": 100},
            "source_mark": "model",
        }
        for n in NAMES
    ]
    added = call(ctx, ws, "propose_check", checks=checks)
    assert added["ok"] and not added["refused"] and len(added["accepted"]) == WIDTH - 1
    assert items.check_data_checks(ws).ok, items.check_data_checks(ws).reason


def test_a_batch_with_one_bad_entry_stores_the_good_ones_and_names_the_bad_one(state):
    ctx, ws = state
    result = call(
        ctx,
        ws,
        "set_dictionary_row",
        rows=[
            {"column": "Pay", "unit": "dollars"},
            {"column": "Nope", "meaning": "x"},
            {"column": "JobSat", "min": 1},
            {"column": "WorkExp", "unit": "years"},
        ],
    )
    assert result["ok"]
    assert [a["column"] for a in result["accepted"]] == ["Pay", "WorkExp"]
    by = {r["entry"]: r for r in result["refused"]}
    assert set(by) == {"Nope", "JobSat"}
    assert "not in the dictionary" in by["Nope"]["error"]
    assert "rule_source" in by["JobSat"]["error"] and by["JobSat"]["next"]
    assert row_of(ws, "Pay")["unit"] == "dollars" and row_of(ws, "WorkExp")["unit"] == "years"
    assert row_of(ws, "JobSat").get("min") is None


def test_a_rule_field_sent_as_null_needs_no_rule_source(state):
    # a model sends every field of the schema; null rule fields set no rule
    ctx, ws = state
    nulls = {"min": None, "max": None, "levels": None, "unique": None}
    mark = row_of(ws, "WorkExp").get("source_mark")
    result = call(
        ctx,
        ws,
        "set_dictionary_row",
        rows=[
            {"column": "WorkExp", "time_axis": "before", **nulls},
            {"column": "JobSat", **nulls, "min": 1},
        ],
    )
    assert [a["column"] for a in result["accepted"]] == ["WorkExp"]
    assert row_of(ws, "WorkExp")["time_axis"] == "before"
    assert row_of(ws, "WorkExp").get("source_mark") == mark
    # positive control: a real rule among the nulls still needs its source
    by = {r["entry"]: r for r in result["refused"]}
    assert "rule_source" in by["JobSat"]["error"]


def test_a_check_batch_with_one_bad_entry_adds_the_good_ones_and_names_the_bad_one(state):
    ctx, ws = state
    result = call(
        ctx,
        ws,
        "propose_check",
        checks=[
            {
                "kind": "range",
                "columns": ["JobSat"],
                "params": {"min": 1, "max": 10},
                "source_mark": "model",
            },
            {"kind": "levels", "columns": ["RemoteWork"], "source_mark": "model"},
            {
                "kind": "range",
                "columns": ["Pay"],
                "params": {"max": 10_000_000},
                "source_mark": "model",
            },
        ],
    )
    assert result["ok"]
    assert [a["check_id"] for a in result["accepted"]] == ["range:JobSat", "range:Pay"]
    [bad] = result["refused"]
    assert bad["entry"] == "levels:RemoteWork" and "allowed" in bad["error"]
    runs = ws.get("data_checks")["runs"]
    assert {"range:JobSat", "range:Pay"} <= set(runs) and "levels:RemoteWork" not in runs


def test_a_no_rule_batch_records_the_good_entries_and_names_the_bad_one(state):
    ctx, ws = state
    result = call(
        ctx,
        ws,
        "record_no_rule",
        entries=[
            {"kind": "no_unit", "columns": ["Pay"], "reason": "currency varies"},
            {"kind": "no_unit", "columns": ["Nope"], "reason": "r"},
            {"kind": "no_unit", "columns": ["WorkExp"], "reason": " "},
        ],
    )
    assert result["ok"] and [a["columns"] for a in result["accepted"]] == [["Pay"]]
    assert {r["entry"] for r in result["refused"]} == {"no_unit:Nope", "no_unit:WorkExp"}
    assert [w["columns"] for w in ws.get("check_waivers")] == [["Pay"]]


def test_a_batch_where_every_entry_is_refused_is_an_error_with_every_reason(state):
    ctx, ws = state
    before = dictionary_of(ws)
    result = call(
        ctx,
        ws,
        "set_dictionary_row",
        rows=[{"column": "Nope", "meaning": "x"}, {"column": "Pay", "min": 1}],
    )
    assert "Nope: " in result["error"] and "Pay: " in result["error"]
    assert len(result["refused"]) == 2 and not result["accepted"]
    assert dictionary_of(ws) == before


def test_a_repeated_accepted_entry_acts_as_a_repeated_single_call_did(state):
    ctx, ws = state
    entry = {"column": "Pay", "min": 1000, "max": 1_000_000, "rule_source": "model"}
    first = call(ctx, ws, "set_dictionary_row", rows=[entry])
    again = call(ctx, ws, "set_dictionary_row", rows=[entry])
    assert first["ok"] and again["ok"] and not again["refused"]
    assert first["accepted"] == again["accepted"]
    assert row_of(ws, "Pay")["min"] == 1000 and row_of(ws, "Pay")["max"] == 1_000_000
    check = {"kind": "not_missing", "columns": ["JobSat"], "source_mark": "model", "id": "full"}
    assert call(ctx, ws, "propose_check", checks=[check])["ok"]
    repeat = call(ctx, ws, "propose_check", checks=[check])
    assert "error" in repeat and "a check named full exists" in repeat["error"]
    twice = call(ctx, ws, "propose_check", checks=[{**check, "id": "two"}, {**check, "id": "two"}])
    assert [a["check_id"] for a in twice["accepted"]] == ["two"]
    assert "exists" in twice["refused"][0]["error"]


def test_the_question_for_a_row_batch_shows_one_plain_line_per_column():
    text = question(
        "set_dictionary_row",
        rows=[
            {
                "column": "age",
                "meaning": "student's age",
                "unit": "years",
                "time_axis": "concurrent",
            },
            {"column": "score", "min": 0, "max": 100, "rule_source": "file"},
            {"column": "hours", "role": "covariate", "time_axis": "before"},
        ],
    )
    assert text.split("\n") == [
        "age: student's age, years, an exposure may have changed it",
        "score: valid from 0 to 100, source: the data file",
        "hours: covariate, fixed, or earlier than any exposure can act",
    ]
    assert "params" not in text and "{" not in text


def test_the_question_for_a_check_batch_shows_one_plain_line_per_check():
    text = question(
        "propose_check",
        checks=[
            {
                "kind": "range",
                "columns": ["age"],
                "params": {"min": 0, "max": 100},
                "source_mark": "file",
            },
            {
                "kind": "levels",
                "columns": ["sex"],
                "params": {"allowed": ["f", "m"]},
                "source_mark": "codebook",
            },
            {"kind": "not_greater", "columns": ["start", "end"], "source_mark": "model"},
        ],
    )
    assert text.split("\n") == [
        "age: valid from 0 to 100 (source: the data file)",
        "sex: only these values: f, m (source: the codebook)",
        "start: must not exceed end (source: the assistant's reading)",
    ]
    assert "params" not in text and "kind" not in text


def test_the_question_for_a_no_rule_batch_shows_one_plain_line_per_column():
    text = question(
        "record_no_rule",
        entries=[
            {"kind": "no_unit", "columns": ["rank"], "reason": "an ordinal position"},
            {"kind": "no_bound", "columns": ["mood"], "reason": "an open scale"},
            {"kind": "no_unit", "columns": ["code"], "reason": "a label"},
        ],
    )
    assert text.split("\n") == [
        "rank: has no unit (an ordinal position)",
        "mood: has no valid range (an open scale)",
        "code: has no unit (a label)",
    ]
