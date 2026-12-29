"""A 999 that only three rows hold raises no finding; the platform keeps the agent in its step
until it has asked the researcher about it, then until a step empties it. And a question left for
later can be answered afterwards, which lets go what waited on it."""

import json

import pytest
from agents.testing import assistant_message, function_call

from management.workspace.data import few_codes
from tests.helpers.harness import Harness
from tests.integration.workspace import test_workspace_data_agent as data_agent
from tests.integration.workspace.helpers import at_phase, records, settle, turn
from tests.integration.workspace.test_workspace_data_agent import ask, ready, script, sent
from tests.integration.workspace.test_workspace_hitl import _decide, _payloads

MOVE = {"to": "treat", "summary": "the findings are explained"}
CODE_QUESTION = "What does 999 mean in the column previous?"


@pytest.fixture
def three_rows(monkeypatch):
    plain = data_agent.table

    def table(*args, **kwargs):
        frame = plain(*args, **kwargs)
        frame.loc[[11, 150, 290], "previous"] = 999
        return frame

    monkeypatch.setattr(data_agent, "table", table)


def _move(call_id: str):
    return [function_call("propose_phase_change", MOVE, call_id=call_id)]


def _question(**more) -> dict:
    return ask(CODE_QUESTION, [few_codes.IS_CODE, few_codes.IS_VALUE], scope=["previous"], **more)


async def test_a_code_few_rows_hold_is_asked_before_the_next_step(harness: Harness, three_rows):
    steps = [
        _move("early"),
        [function_call("ask_researcher", _question(), call_id="q")],
        _move("forgot"),
        [assistant_message("I will empty it")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps)
        await at_phase(harness, w.ws["id"], "diagnose")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        held = sent(w.s.model, "early")
        assert "999" in held and '"previous"' in held and "ask_researcher" in held
        await _decide(client, w, "q", response="choose", answer=few_codes.IS_CODE)
        await settle(harness)
        assert "to_missing" in sent(w.s.model, "forgot")


async def test_left_for_later_it_is_put_again_in_the_last_step_that_can_act(
    harness: Harness, three_rows
):
    code = "A code for missing information"  # the agent words its options itself
    question = ask(CODE_QUESTION, [code, "A real count"], scope=["previous"])
    on = {"to": "explore", "summary": "the table is clean"}
    steps = [
        [function_call("ask_researcher", question, call_id="q1")],
        [function_call("propose_phase_change", on, call_id="held")],
        [function_call("ask_researcher", question, call_id="q2")],
        [function_call("propose_phase_change", on, call_id="forgot")],
        [assistant_message("done")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps)
        await at_phase(harness, w.ws["id"], "treat")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q1", response="defer")
        await settle(harness)
        assert "same question" in sent(w.s.model, "held")
        await _decide(client, w, "q2", response="choose", answer=code)
        await settle(harness)
        assert "to_missing" in sent(w.s.model, "forgot")


async def test_a_real_value_or_no_such_value_holds_nothing_back(harness: Harness, three_rows):
    steps = [
        [function_call("ask_researcher", _question(), call_id="q")],
        _move("on"),
        [assistant_message("done")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps)
        await at_phase(harness, w.ws["id"], "diagnose")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer=few_codes.IS_VALUE)
        await settle(harness)
        assert "999" not in sent(w.s.model, "on")


async def test_a_table_without_such_a_value_is_not_held_back(harness: Harness):
    async with harness.client() as client:
        w = await ready(harness, client, [_move("on"), [assistant_message("done")]])
        await at_phase(harness, w.ws["id"], "diagnose")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "very few rows" not in sent(w.s.model, "on")


async def test_a_model_that_never_asks_is_let_go(harness: Harness, three_rows):
    steps = [_move(f"m{i}") for i in range(few_codes.HELD_AT_MOST + 1)]
    async with harness.client() as client:
        w = await ready(harness, client, [*steps, [assistant_message("done")]])
        await at_phase(harness, w.ws["id"], "diagnose")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "very few rows" in sent(w.s.model, "m0")
        assert "very few rows" not in sent(w.s.model, f"m{few_codes.HELD_AT_MOST}")


async def test_a_question_left_for_later_is_answered_and_lets_go_what_waited(harness: Harness):
    words = "Is the call's length known before you learn the result?"
    question = ask(words, ["yes", "no"], blocks=["data_documents"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [function_call("data_documents", {}, call_id="waits")],
            [assistant_message("I wait")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="defer")
        await settle(harness)
        assert "left for later" in sent(w.s.model, "waits")

        url = f"{w.s.base}/{w.ws['id']}/questions/deferred"
        body = {"question": words, "response": "choose", "answer": "yes"}

        async def post(**change):
            return await client.post(url, json={**body, **change}, headers=w.s.headers)

        unknown = await post(question="Was this ever asked?")
        assert unknown.status_code == 409
        assert unknown.json()["error"]["code"] == "NO_DEFERRED_QUESTION"
        assert (await post(answer="maybe")).status_code == 422
        done = await post()
        assert done.status_code in (200, 201), done.text
        rows = await records(harness, w.ws["id"])
        kept = _payloads(rows, "ask.resolved")[0]
        assert kept["answer"] == "yes" and kept["was_deferred"] is True
        assert (await post()).status_code == 409  # answered once

        script(harness, w, [
            [function_call("data_documents", {}, call_id="goes")],
            [function_call("ask_researcher", question, call_id="again")],
            [assistant_message("thanks")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "documents" in json.loads(sent(w.s.model, "goes"))
        assert "already_answered" in sent(w.s.model, "again")
