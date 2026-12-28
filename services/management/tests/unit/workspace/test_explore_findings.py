"""The findings a version was published with reach the cells whose code reads their column."""

from management.workspace.explore import catalog
from management.workspace.explore.issues import findings_reaching

FLOOR = {
    "finding_id": "finding-1", "kind": "floor_ceiling", "columns": ["minutes_waited"],
    "limitation": "unknown_findings", "statistic": {"name": "floor_share", "value": 0.25},
    "readings": [],
}  # fmt: skip
RARE = {
    "finding_id": "finding-2", "kind": "sparse_levels", "columns": ["district"],
    "limitation": "unknown_findings", "statistic": {"name": "sparse_share", "value": 0.002},
    "readings": ["a real rare level", "a typing or coding error"],
}  # fmt: skip
CODE = "result_df = df.groupby('district')['minutes_waited'].mean().reset_index()"


def _cell(code=CODE, effects=()):
    return {"status": "ok", "code": code, "effects": {"effects": list(effects)}}


def test_a_finding_reaches_a_cell_whose_code_names_its_column():
    here = findings_reaching(_cell(), [FLOOR, RARE])
    assert [(f["finding_id"], f["column"]) for f in here] == [
        ("finding-1", "minutes_waited"),
        ("finding-2", "district"),
    ]
    assert findings_reaching(_cell("result_df = df.groupby('insurance').size()"), [FLOOR]) == []
    assert findings_reaching({**_cell(), "status": "failed"}, [FLOOR]) == []


def test_a_finding_on_a_column_the_code_dropped_or_blanked_does_not_reach_it():
    blanked = {"kind": "cells_blanked", "column": "minutes_waited", "values": [{"value": -1}]}
    dropped = {"kind": "rows_dropped", "marks": [{"column": "district", "values": []}]}
    assert findings_reaching(_cell(effects=[blanked]), [FLOOR, RARE]) == [
        {**RARE, "column": "district"}
    ]
    assert findings_reaching(_cell(effects=[dropped]), [RARE]) == []


def test_a_value_of_the_table_is_shown_as_the_table_holds_it():
    """A year is no result: "2,019", and 1234.5 as "1,234", are other values."""
    assert [catalog._shown(v) for v in (2019.0, 1234.5, 0.25)] == ["2019", "1234.5", "0.25"]


def test_each_finding_reads_with_its_measure_and_readings():
    cell = {**_cell(), "findings_here": findings_reaching(_cell(), [FLOOR, RARE])}
    english = catalog.present(cell)["findings_here"]
    assert "floor ceiling in minutes_waited (floor_share = 0.25)" in english[0]["text"]
    assert "a real rare level / a typing or coding error" in english[1]["text"]


def test_a_code_the_data_workspace_found_says_its_rows_and_how_to_ask_again(monkeypatch):
    from logos_data.objects import Finding

    from management.workspace.explore import issues

    code = Finding(
        id="finding-3", check="end_codes", check_version="1", kind="end_code",
        columns=["minutes_waited"],
        counts={"n_rows": 2109}, statistics={"value": -1.0, "readings": ["a code", "a real value"]},
    )  # fmt: skip
    assert issues._ask_again(code) == {
        "ask_again": {"missing_values": [{"column": "minutes_waited", "values": [-1]}]}
    }
    item = {
        "finding_id": "finding-3", "kind": "end_code", "columns": ["minutes_waited"],
        "limitation": "codes_among_values", "statistic": {"value": -1.0}, "rows": 2109,
        "readings": ["a code", "a real value"],
    }  # fmt: skip
    cell = {**_cell(), "findings_here": findings_reaching(_cell(), [item])}
    (shown,) = catalog.present(cell)["findings_here"]
    assert "end code in minutes_waited (-1) on 2109 rows" in shown["text"]
    assert (
        issues._ask_again(
            Finding(id="f", check="x", check_version="1", kind="floor_ceiling", columns=["a"])
        )
        == {}
    )
