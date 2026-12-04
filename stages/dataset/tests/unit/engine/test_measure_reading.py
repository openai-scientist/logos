"""The measure of a numeric column is the agent's reading of its meaning, with a reason: code only
proposes it from the values, and a reviewer's finding on a measure is repaired with the dictionary
tool and then answered."""

from __future__ import annotations

import pytest
from logos_contract.handoff_decisions import COLUMN_MEASURE
from logos_engine import decisions
from logos_engine.challenges import AnswerArgs, answer_tool, opened

from logos_dataset import ledger
from logos_dataset.workspace import dictionary_of
from tests.support import call, one_row, prepared


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def card_variable(ws, column):
    return next(v for v in ws.get("data_card")["variables"] if v["name"] == column)


def row(ws, column):
    return next(r for r in dictionary_of(ws) if r["column"] == column)


def test_the_agent_reads_the_measure_and_a_finding_on_it_is_answered(state):
    ctx, ws = state
    proposed = card_variable(ws, "JobSat")
    assert (proposed["measure"], proposed["measure_source"]) == ("ordinal", "code")
    code_record = decisions.in_force(ledger.held(ws), COLUMN_MEASURE, "JobSat")
    assert code_record is not None and code_record.by == "code"

    finding = {
        "verification": "confirmed",
        "severity": "major",
        "anchor": f"{code_record.id}#1",
        "evidence": "ordinal",
        "failure_scenario": "JobSat is a score in points, not a ladder of ordered labels",
        "record_id": code_record.id,
    }
    assert decisions.attach_review(ws, [finding], "dataset", ledger.held(ws))
    [(record, raised)] = opened(decisions.of_workspace(ws), "dataset")
    args = AnswerArgs(
        record_id=record.id,
        challenge_id=raised.id,
        answer="change",
        reason="the measure was read again from the meaning of the column",
    )
    # positive control: with the record unchanged the answer is refused
    assert "did not change" in answer_tool(ws, "dataset").run(ctx, args)["error"]

    stored = one_row(
        ctx, ws, column="JobSat", measure="scale", reason="a score in points from 1 to 10"
    )
    assert stored["ok"] and [e["column"] for e in stored["accepted"]] == ["JobSat"]
    assert "error" not in answer_tool(ws, "dataset").run(ctx, args)

    after = decisions.of_workspace(ws)
    now = decisions.in_force(after, COLUMN_MEASURE, "JobSat")
    assert (now.value, now.by, now.status) == ("scale", "agent", "standing")
    assert now.reason == "a score in points from 1 to 10"
    assert [c.state for r in after for c in r.challenges] == ["changed"]
    shown = card_variable(ws, "JobSat")
    assert (shown["measure"], shown["measure_source"]) == ("scale", "llm")
    assert row(ws, "JobSat")["measure"] == "scale"


def test_whole_numbers_are_not_a_count_unless_the_agent_reads_them_as_one(state):
    ctx, ws = state
    held = {v["name"]: v for v in ws.get("data_card")["variables"]}
    whole = [
        v
        for v in held.values()
        if v["type"] == "numeric" and v["measure_source"] == "code" and v["measure"] == "count"
    ]
    assert whole == []  # positive control below: the agent can still name a count
    stored = one_row(ctx, ws, column="WorkExp", measure="count", reason="years are counted up")
    assert stored["ok"] and card_variable(ws, "WorkExp")["measure"] == "count"


def test_a_measure_that_cannot_be_set_is_named_and_the_rest_of_the_batch_is_kept(state):
    ctx, ws = state
    text = next(v["name"] for v in ws.get("data_card")["variables"] if v["type"] == "string")
    result = call(
        ctx,
        ws,
        "set_dictionary_row",
        rows=[
            {"column": "JobSat", "measure": "scale", "reason": "a score in points"},
            {"column": "WorkExp", "measure": "scale"},
            {"column": text, "measure": "scale", "reason": "read as numbers"},
        ],
    )
    assert [e["column"] for e in result["accepted"]] == ["JobSat"]
    assert {e["entry"] for e in result["refused"]} == {"WorkExp", text}
    assert card_variable(ws, "WorkExp")["measure_source"] == "code"
