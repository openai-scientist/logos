"""Sensitive attributes: code marks the columns, the researcher confirms or removes a mark."""

from __future__ import annotations

import pandas as pd
from logos_contract.handoff import DatasetSnapshot

from logos_dataset import handoff
from logos_dataset.workspace import put
from tests.support import as_researcher, call, mapped, prepared


def _table() -> bytes:
    rows = [
        {
            "ResponseId": i,
            "gender": ["Male", "Female", "Non-binary"][i % 3],
            "Income": 20_000 + (i * 313) % 50_000,
            "Age": 20 + i % 40,
            "Outcome": i % 2,
        }
        for i in range(1, 121)
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode()


def test_a_table_with_gender_and_income_gets_both_marked(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table())
    card = handoff.build_data_card(ws)
    marks = {m["column"]: (m["kind"], m["confirmed"]) for m in card["sensitive"]}
    assert marks == {"gender": ("sex_gender", False), "Income": ("income", False)}
    # no answer yet: each mark is recorded as an assumption that keeps it
    assert len(ctx.assumed) == 2


def test_a_column_with_no_sensitive_name_or_values_is_not_marked(tmp_path):
    _, ws = prepared(tmp_path, validation=False, primary=_table())
    assert "Age" not in {m["column"] for m in handoff.build_data_card(ws)["sensitive"]}


def test_values_alone_mark_a_column(tmp_path):
    frame = pd.DataFrame({"grp": ["Male", "Female"] * 60, "x": range(120)})
    _, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    marks = handoff.build_data_card(ws)["sensitive"]
    assert [(m["column"], m["kind"]) for m in marks] == [("grp", "sex_gender")]


def test_a_confirmed_no_removes_the_mark_and_a_yes_confirms_it(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table())
    unanswered = call(ctx, ws, "confirm_sensitive", column="Income", answer="no")
    assert (
        unanswered["confirmed"] is False
    )  # an answer that is not the researcher's changes nothing
    assert {m["column"] for m in handoff.build_data_card(ws)["sensitive"]} == {"gender", "Income"}
    with as_researcher():
        call(ctx, ws, "confirm_sensitive", column="Income", answer="no")
        call(ctx, ws, "confirm_sensitive", column="gender", answer="yes")
    card = handoff.build_data_card(ws)
    assert card["sensitive"] == [{"column": "gender", "kind": "sex_gender", "confirmed": True}]
    mapped(ctx, ws)
    snapshot = DatasetSnapshot.model_validate(handoff.build_snapshot(ws))
    assert snapshot.sensitive_columns == {"gender": "sex_gender"}


def test_the_tool_refuses_a_column_that_code_did_not_mark(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_table())
    result = call(ctx, ws, "confirm_sensitive", column="Age", answer="yes")
    assert "not a column that code marked" in result["error"]
    assert not (ws.get("sensitive") or {}).get("answers")
    put(ws, "sensitive", {"marks": {}, "answers": {}})
    assert handoff.build_data_card(ws)["sensitive"] == []
