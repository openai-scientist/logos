"""Who decides, through the API with a scripted model (decision-rights-1). In together and auto
mode no data tool stops the turn: an item of the researcher is applied provisionally, listed in
``progress.decisions`` and changed through ``POST data/decisions/{id}``; in guided mode the step
waits on its card and the route answers that card, once. A question never waits and needs
options with one recommended. The seal is only proposed by the agent and waits for a click; a
tool reading the outcome meanwhile is refused with that reason. The researcher's word is the
decision only on the item and value it answered. Classifying needs evidence; the agent's
verification starts the critique."""

import json

import pytest
from agents.testing import assistant_message, function_call

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import add_step, agent_session, records, settle
from tests.integration.workspace.test_workspace_prepare import (
    _finished,
    _prepared,
    _received,
    _say,
)

PROVISIONAL = "agent:provisional"
STEP = {
    "kind": "to_missing", "columns": ["pdays"],
    "params": {"values": [999], "reason": "not_applicable"},
    "reason": "999 is no number of days",
}  # fmt: skip


async def _proposed(harness, client, s, ws) -> str:
    made = await add_step(harness, client, s, ws, **STEP)
    assert made.status_code == 201, made.text
    return made.json()["data"]["steps"][-1]["id"]


async def _progress(client, base: str) -> dict:
    response = await client.get(f"{base}/progress")
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _status(rows) -> list[str]:
    return [r.payload["status"] for r in rows if r.kind == "turn.finished"]


async def _decide(client, s, base, item, **body):
    return await client.post(f"{base}/decisions/{item}", json=body, headers=s.headers)


@pytest.mark.parametrize("mode", ["together", "auto"])
async def test_a_step_applies_provisionally_without_stopping_and_the_researcher_takes_it_back(
    harness: Harness, mode
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode=mode)
        step = await _proposed(harness, client, s, ws)
        await _say(harness, client, s, ws, sess, function_call(
            "data_approve_step", {"step_id": step}, call_id="a"))  # fmt: skip
        rows = await records(harness, ws["id"])
        assert "waiting_approval" not in _status(rows)
        assert json.loads(_received(s, "a"))["provisional"] == {"n": 1}
        steps = (await client.get(f"{base}/steps")).json()["data"]
        assert [x["reviewer"] for x in steps if x["id"] == step] == [PROVISIONAL]
        listed = {i["id"]: i for i in (await _progress(client, base))["decisions"]}
        assert listed[f"step:{step}"]["state"] == "provisional"
        # the researcher takes it back: the step leaves the recipe
        undone = await _decide(client, s, base, f"step:{step}", response="decide", value=False)
        assert undone.status_code == 200, undone.text
        steps = (await client.get(f"{base}/steps")).json()["data"]
    assert step not in [x["id"] for x in steps]


async def test_in_guided_mode_the_route_answers_the_waiting_card_once(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode="guided")
        step = await _proposed(harness, client, s, ws)
        await _say(harness, client, s, ws, sess, function_call(
            "data_approve_step", {"step_id": step}, call_id="a"))  # fmt: skip
        assert "waiting_approval" in _status(await records(harness, ws["id"]))
        listed = {i["id"]: i for i in (await _progress(client, base))["decisions"]}
        assert listed[f"step:{step}"]["state"] == "proposed"
        s.model.extend([[assistant_message("xong")]])
        answered = await _decide(
            client, s, base, f"step:{step}", response="decide", prediction="pdays filled"
        )
        assert answered.status_code == 200, answered.text
        assert answered.json()["data"]["card"] == "a"
        await settle(harness)
        rows = await records(harness, ws["id"])
        steps = (await client.get(f"{base}/steps")).json()["data"]
    assert _finished(rows)["a"]["status"] == "ran"
    (mine,) = [x for x in steps if x["id"] == step]
    # the researcher approved it: they are the reviewer, not the agent's provisional choice
    assert mine["state"] == "approved" and mine["reviewer"] not in (PROVISIONAL, None)
    assert sum(1 for r in rows if r.kind == "tool.finished" and r.payload["call_id"] == "a") == 1


async def test_a_question_never_waits_and_needs_options_with_one_recommended(harness: Harness):
    question = {
        "question": "Which column is the outcome?", "kind": "value",
        "context": {"seen": "y holds yes and no", "refs": []},
        "explanation": "the purpose is yours", "safe_default": "y stays provisional",
        "scope": ["y"], "blocks": [], "items": ["outcome"],
    }  # fmt: skip
    one = [{"label": "y", "consequence": "predict y", "recommended": True, "value": "y"}]
    two = [*one, {"label": "none", "consequence": "describe", "recommended": False,
                  "value": "none"}]  # fmt: skip
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(harness, client, s, ws, sess, function_call(
            "data_declare_no_outcome", {}, call_id="n"))  # fmt: skip
        await _say(
            harness, client, s, ws, sess,
            function_call("ask_researcher", {**question, "options": one}, call_id="q1"),
            function_call("ask_researcher", {**question, "options": two}, call_id="q2"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
    assert "waiting_approval" not in _status(rows)
    assert "needs_options" in _received(s, "q1")
    sent = json.loads(_received(s, "q2"))
    assert sent["response"] == "provisional" and sent["value"] == "y"
    assert any(r.kind == "ask.open" for r in rows)


async def test_the_seal_is_proposed_waits_for_a_click_and_is_clicked_by_the_route(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_seal", {"method": "random", "fraction": 0.2}, call_id="seal"),
            function_call("data_label_issues", {}, call_id="look"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
        assert "waiting_approval" not in _status(rows)
        assert "click" in _received(s, "seal")
        assert "click" in _received(s, "look")
        listed = {i["id"]: i for i in (await _progress(client, base))["decisions"]}
        assert listed["seal"]["state"] == "proposed" and listed["seal"]["click"] is True
        clicked = await _decide(client, s, base, "seal", response="decide")
        assert clicked.status_code == 200, clicked.text
        listed = {i["id"] for i in (await _progress(client, base))["decisions"]}
    assert "seal" not in listed


async def test_the_agents_outcome_and_timing_are_provisional_without_the_researchers_word(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode="auto")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_propose_meaning", {"items": [
                {"column": "income", "meaning": "income", "role": "measure"}]}, call_id="m"),
            function_call("data_confirm_role", {
                "column": "income", "role": "outcome", "reason": "the target",
                "evidence_json": '[{"ref": "column:income"}]'}, call_id="o"),
            function_call("data_settle_timing", {
                "column": "pdays", "known_before": True, "reason": "seems so",
                "evidence_json": '[{"ref": "column:pdays"}]'}, call_id="t"),
        )  # fmt: skip
        listed = {i["id"]: i for i in (await _progress(client, base))["decisions"]}
        handed = (await client.get(f"{base}/handoff")).json()["data"]
    assert json.loads(_received(s, "o"))["provisional"] == {"n": 1}
    assert listed["outcome"]["state"] == "provisional"
    sent = json.loads(_received(s, "t"))
    assert sent["provisional"] == {"n": 1} and sent["forbidden"] == {"n": 1}
    assert listed["timing:pdays"]["state"] == "provisional"
    assert listed["timing:pdays"]["value"] is False  # the safe side
    assert any(
        c["kind"] == "forbidden_column" and c["columns"] == ["pdays"] for c in handed["constraints"]
    )


async def test_the_researchers_word_binds_only_the_item_and_value_it_answered(harness: Harness):
    question = {
        "question": "Which column is the outcome?", "kind": "value",
        "context": {"seen": "two candidates", "refs": []}, "explanation": "the purpose",
        "safe_default": "provisional", "scope": [], "blocks": [], "items": ["outcome"],
        "options": [
            {"label": "y", "consequence": "predict y", "recommended": True, "value": "y"},
            {"label": "income", "consequence": "predict income", "recommended": False,
             "value": "income"},
        ],
    }  # fmt: skip
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_propose_meaning", {"items": [
                {"column": "income", "meaning": "income", "role": "measure"},
                {"column": "y", "meaning": "subscribed", "role": "measure"}]}, call_id="m"),
            function_call("data_confirm_role", {
                "column": "income", "role": "outcome", "reason": "a guess",
                "evidence_json": '[{"ref": "column:income"}]'}, call_id="guess"),
            function_call("ask_researcher", question, call_id="q"),
        )  # fmt: skip
        assert not _received(s, "q").startswith("refused"), _received(s, "q")
        answered = await _decide(client, s, base, "outcome", response="decide", value="y")
        assert answered.status_code == 200, answered.text
        rows = await records(harness, ws["id"])
        (answer,) = [r.payload for r in rows if r.kind == "ask.answered"]
        ref = f"answer:{answer['answer_id']}"
        await _say(
            harness, client, s, ws, sess,
            function_call("data_confirm_role", {
                "column": "income", "role": "outcome", "reason": "the answer",
                "evidence_json": json.dumps([{"ref": ref}])}, call_id="other"),
        )  # fmt: skip
        listed = {i["id"]: i for i in (await _progress(client, base))["decisions"]}
        assert listed["outcome"]["state"] == "provisional"  # it answered y, not income
        await _say(harness, client, s, ws, sess, function_call("data_confirm_role", {
            "column": "y", "role": "outcome", "reason": "the answer",
            "evidence_json": json.dumps([{"ref": ref}])}, call_id="same"))  # fmt: skip
        listed = {i["id"] for i in (await _progress(client, base))["decisions"]}
    assert json.loads(_received(s, "same"))["provisional"] == {"n": 0}
    assert "outcome" not in listed


async def test_classifying_needs_evidence_and_the_agents_verification_starts_the_critique(
    harness: Harness, monkeypatch
):
    from management.workspace.data import critic

    started: list[bool] = []
    monkeypatch.setattr(
        critic.Critics,
        "start",
        lambda self, *a, only_if_needed=False, **k: started.append(only_if_needed),
    )
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        found = (await client.get(f"{base}/findings")).json()["data"]
        problem = next(f for f in found if f["kind"] not in ("clear", "skipped")
                       and not f["reads_outcome"])  # fmt: skip
        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_classify_finding", {
                "finding_id": problem["id"], "status": "signal", "reason": "real",
                "evidence_json": "[]"}, call_id="bare"),
            function_call("data_classify_finding", {
                "finding_id": problem["id"], "status": "signal", "reason": "real",
                "evidence_json": json.dumps([{"ref": problem["id"]}])}, call_id="backed"),
            function_call("data_verify", {}, call_id="v"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
    assert _received(s, "bare").startswith("refused")
    assert _finished(rows)["backed"]["status"] == "ran"
    assert _finished(rows)["v"]["status"] == "ran"
    assert started == [True]


async def test_a_step_handed_to_the_system_is_not_applied_and_answers_its_finding(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        step = await _proposed(harness, client, s, ws)
        handed = await _decide(client, s, base, f"step:{step}", response="delegate")
        assert handed.status_code == 200, handed.text
        steps = (await client.get(f"{base}/steps")).json()["data"]
        listed = {i["id"] for i in (await _progress(client, base))["decisions"]}
        no_default = await _decide(client, s, base, "outcome", response="delegate")
    (mine,) = [x for x in steps if x["id"] == step]
    assert mine["state"] == "rejected" and mine["reviewer"] == "system:delegated"
    assert f"step:{step}" not in listed
    assert no_default.status_code == 409 and "no default" in no_default.text
