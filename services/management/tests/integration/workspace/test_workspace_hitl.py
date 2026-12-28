"""The researcher and the agent of a Workspace work together, through the API with scripted models:
a question clarified comes back and one answered is not asked again; the critic checks an answer
of fact; the agent settles a role and a timing with evidence, the researcher corrects; a number no
run gave is marked; the memory holds no withheld value; a message sent during a turn is heard."""

import asyncio
import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_dataset.dictionary import add_document
from logos_dataset.runs import add_run
from sqlalchemy import select

from management.workspace import settled as upstream
from management.workspace.answer_check import open_text
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.models import AgentMemoryItem, Workspace
from management.workspace.record import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    at_phase,
    records,
    settle,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data_agent import (
    ask,
    script,
    sent,
)
from tests.integration.workspace.test_workspace_prepare import _prepared


async def ready(harness, client, steps) -> SimpleNamespace:
    """A data Workspace whose table was checked, and a session of its agent, which makes
    ``steps``; the setup is remembered between the tests."""
    s, ws, base = await _prepared(harness, client, sealed=False)
    harness.app.state.workspace_sandbox = lambda: None
    s.model.extend(steps)
    session = await agent_session(client, s, ws["id"])
    return SimpleNamespace(s=s, ws=ws, base=base, session=session)


def _refusal(text: str) -> dict:
    assert text.startswith("refused: "), text
    return json.loads(text.removeprefix("refused: "))


async def _decide(client, w, call_id: str, **decision) -> None:
    url = f"{w.s.base}/{w.ws['id']}/sessions/{w.session['id']}/approvals"
    done = await client.post(
        url, json={"decisions": [{"call_id": call_id, "approve": True, **decision}]},
        headers=w.s.headers,
    )  # fmt: skip
    assert done.status_code == 202, done.text


def _payloads(rows, kind: str) -> list[dict]:
    return [r.payload for r in rows if r.kind == kind]


# ---- the responses to a question --------------------------------------------------------------


async def test_clarify_brings_the_same_question_back_and_an_answered_one_is_not_asked_again(
    harness: Harness,
):
    question = ask("What is one row of this data?", ["one client", "one call"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q1")],
            [function_call("ask_researcher", question, call_id="q2")],
            [assistant_message("thanks")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q1", response="clarify", answer="What do you mean by a row?")
        await settle(harness)
        back = json.loads(sent(w.s.model, "q1"))
        assert back["response"] == "clarify" and "ask your question again when" in back["next"]
        rows = await records(harness, w.ws["id"])
        asked = _payloads(rows, "approval.requested")
        assert [a["call_id"] for a in asked] == ["q1", "q2"]  # asked again, not refused
        # what the screen draws the card from
        assert asked[0]["question"] == question["question"]
        assert asked[0]["options"] == question["options"]
        await _decide(client, w, "q2", response="answer", answer="each row is one call")
        await settle(harness)
        assert json.loads(sent(w.s.model, "q2"))["answer"] == "each row is one call"
        decided = _payloads(await records(harness, w.ws["id"]), "approval.decided")
        assert (decided[-1]["response"], decided[-1]["answer"]) == (
            "answer", "each row is one call")  # fmt: skip

        # the next turn: a method question is settled by its recommendation and waits for nobody;
        # the same question is put again, and comes back with the answer given before
        method = ask("How to read 999 in pdays?", ["as missing", "as a number"], kind="method")
        script(harness, w, [
            [function_call("ask_researcher", method, call_id="method")],
            [function_call("ask_researcher", question, call_id="q3")],
            [assistant_message("each row is one call, as you said")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q3", response="answer", answer="each row is one client")
        await settle(harness)
        again = json.loads(sent(w.s.model, "q3"))
        assert again["answer"] == "each row is one client"
        assert again["answered_before"] == "each row is one call"
        rows = await records(harness, w.ws["id"])
        chose = json.loads(sent(w.s.model, "method"))
        assert chose["response"] == "method" and chose["chosen"] == "as missing"
        assert _payloads(rows, "ask.method_chosen")[0]["chosen"] == "as missing"


async def test_a_picture_is_drawn_from_a_run_and_a_number_no_run_gave_is_marked(harness: Harness):
    """The researcher decides on what they see: a bar nobody measured goes back to the agent
    before the card, a sentence with such a number carries a mark, and the agent is told."""

    def drawn(source, far):
        return {"form": "bars", "title": "Rows by price", "source": source, "items": [
            {"label": "like the others", "value": 40587},
            {"label": "about 100 times", "value": far, "stands_out": True}]}  # fmt: skip

    async with harness.client() as client:
        w = await ready(harness, client, [])
        run = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(w.ws["id"]),
            lambda r: add_run(r, command="python3 a.py", image="logos-sandbox:test", status="ok",
                              version_id=service.latest(r).id,
                              output={"text": "ratio 0.3 3 count 40587\nratio 70 150 count 826"}),
            Actor("agent", None, "assistant:test"),
        )  # fmt: skip
        question = ask("What should we do with these prices?", ["divide by 100", "keep them"])

        def why(says: str) -> dict:
            reason = {"says": says, "source": "counted", "ref": run.id}
            return {**question["context"], "evidence": [reason]}

        script(harness, w, [
            [function_call("ask_researcher", {**question, "picture": drawn(run.id, 900)},
                           call_id="made_up")],
            [function_call("ask_researcher", {**question, "context": {
                **question["context"], "evidence": [{"reason": "none"}]}}, call_id="broken")],
            [function_call("ask_researcher", {**question, "picture": drawn(run.id, 826),
                                              "context": why("826 rows sit apart, not 901")},
                           call_id="true")],
            [function_call("show_researcher", {"headline": "The prices are settled",
                                               "evidence": [{"says": "You chose to divide",
                                                             "source": "your own words"}],
                                               "picture": drawn(run.id, 826)}, call_id="show")],
            [assistant_message("done")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "900" in _refusal(sent(w.s.model, "made_up"))["message"]
        (card,) = _payloads(await records(harness, w.ws["id"]), "approval.requested")
        assert card["call_id"] == "true"
        assert card["arguments"]["picture"]["items"][1]["value"] == 826
        assert card["context"]["evidence"][0]["not_found"] == ["901"]
        (asked,) = [r for r in await records(harness, w.ws["id"]) if r.kind == "approval.requested"]
        assert [r["id"].split("~")[0] for r in asked.refs] == [run.id]
        await _decide(client, w, "true", response="choose", answer="divide by 100")
        await settle(harness)
        assert "901" in json.loads(sent(w.s.model, "true"))["marked_on_the_card"][0]
        (shown,) = [
            x
            for x in _payloads(await records(harness, w.ws["id"]), "researcher.shown")
            if "key" not in x
        ]  # fmt: skip - code's own cards have one
    assert shown["headline"] == "The prices are settled" and shown["picture"]["source"] == run.id


# ---- the critic checks an answer of fact --------------------------------------------------------


async def test_an_answer_the_documents_contradict_is_reported_with_evidence_never_overwritten(
    harness: Harness,
):
    text = "previous: number of contacts. The duration is not known before a call is performed."
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [])
        doc = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(w.ws["id"]),
            lambda r: add_document(r, "names.txt", text, "upload"), Actor("user", None, None),
        )  # fmt: skip
        critic = ScriptedModel([
            [function_call("critic_conclude", {
                "verdict": "contradicts", "text": "the documentation says the opposite",
                "evidence": [{"ref": doc.sha256, "quote": "not in the text"}],
                "why": "check"}, call_id="bad")],
            [function_call("critic_conclude", {
                "verdict": "contradicts",
                "text": "the documentation says the duration is not known before the call",
                "evidence": [{"ref": doc.sha256,
                                              "quote": "The duration is not known before"}],
                "why": "check"}, call_id="good")],
            [function_call("critic_conclude", {
                "verdict": "consistent",
                "text": "the documentation says the duration is known only after the call",
                "evidence": [{"ref": doc.sha256,
                                              "quote": "The duration is not known before"}],
                "why": "check"}, call_id="holds")],
        ])  # fmt: skip
        critic.model = "critic-model"
        script(harness, w, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("Noted; I go on while the critic checks it.")],
        ])  # fmt: skip
        models = {"assistant": w.s.model}
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else models["assistant"]
        )
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer="yes")
        await settle(harness)
        # the turn did not wait for the critic: the answer came back with the check under way
        result = json.loads(sent(models["assistant"], "q"))
        assert result == {"response": "choose", "answer": "yes", "check": "checking",
                          "next": result["next"]}  # fmt: skip
        assert "in the background" in result["next"]
        assert sent(critic, "bad").startswith("refused: evidence that does not hold")
        rows = await records(harness, w.ws["id"])
        (checking,) = _payloads(rows, "critic.answer_checking")
        (found,) = _payloads(rows, "critic.answer_contradiction")
        assert found["check_id"] == checking["check_id"]
        assert found["answer"] == "yes" and found["evidence"][0]["ref"] == doc.sha256
        (decided,) = _payloads(rows, "approval.decided")
        assert decided["answer"] == "yes"  # the researcher's answer stays as it was

        # the next turn's instructions carry the contradiction and its evidence, read by code
        again = ask(
            "Is the call's length written down before or after the call?",
            ["after the call", "before the call"],
            follows_check=found["check_id"],
        )
        models["assistant"] = w.s.model = ScriptedModel([
            [function_call("ask_researcher", again, call_id="q2")],
            [assistant_message("Thank you; the length is known only after the call.")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        told = w.s.model.calls[0].system_instructions
        assert 'contradiction on "Is the call\'s length known before the call?"' in told
        assert "The duration is not known before" in told and found["check_id"] in told
        await _decide(client, w, "q2", response="choose", answer="after the call")
        await settle(harness)
        rows = await records(harness, w.ws["id"])
        (holds,) = _payloads(rows, "critic.answer_checked")  # the new answer holds, with why
        assert holds["evidence"][0]["quote"] == "The duration is not known before"
        # asked again: the contradiction is no longer put to the agent
        assert await open_text(harness.app.state, UUID(w.ws["id"])) is None
        # the Evidence Registry shows both answers with what the critic found
        got = await client.get(f"{w.base}/evidence", params={"type": "fact"})
        assert got.status_code == 200, got.text
        answers = {e["source"]["question"]: e for e in got.json()["data"]["entries"]
                   if e["source"]["kind"] == "researcher"}  # fmt: skip
        assert answers["Is the call's length known before the call?"]["verification"] == (
            "contradicted")  # fmt: skip
        # the critic found it consistent: two models can agree and be wrong, so not "verified"
        assert answers[again["question"]]["verification"] == "not_contradicted"


async def _check_with(harness: Harness, client, critic: ScriptedModel) -> list:
    """One answer of fact checked by ``critic``: the records of the Workspace after it."""
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    w = await ready(harness, client, [
        [function_call("ask_researcher", question, call_id="q")],
        [assistant_message("ok")],
    ])  # fmt: skip
    critic.model = "critic-model"
    assistant = w.s.model
    harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else assistant
    await turn(harness, client, w.s, w.ws["id"], w.session["id"])
    await _decide(client, w, "q", response="choose", answer="yes")
    await settle(harness)
    return await records(harness, w.ws["id"])


@pytest.mark.parametrize(
    ("steps", "kept"),
    [
        # it says in words that nothing contradicts the answer, and never concludes
        ([[assistant_message("Nothing in the documents contradicts the answer.")]], {}),
        # it reports a contradiction without evidence: refused, and kept as it said it
        (
            [
                [
                    function_call(
                        "critic_conclude",
                        {
                            "verdict": "contradicts",
                            "text": "the documentation says the opposite",
                            "evidence": [],
                            "why": "check",
                        },
                        call_id="c",
                    )
                ],
                [assistant_message("The answer contradicts the documentation.")],
            ],
            {
                "refusals": ["contradicts needs evidence"],
                "said": "The answer contradicts the documentation.",
            },
        ),
    ],
    ids=["words_only", "contradiction_without_evidence"],
)
async def test_an_answer_is_never_cleared_without_a_conclusion_code_checked(harness, steps, kept):
    async with harness.client() as client:
        rows = await _check_with(harness, client, ScriptedModel(steps))
    assert _payloads(rows, "critic.answer_checked") == []
    (failed,) = _payloads(rows, "critic.answer_check_failed")
    assert failed["limitation"] == "not independently critiqued"
    assert {key: failed[key] for key in kept} == kept
    assert await open_text(harness.app.state, rows[0].workspace_id) is None


async def test_without_an_independent_critic_the_answer_is_recorded_unchecked(harness: Harness):
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("ok")],
        ])  # fmt: skip
        # the assistant's own model is no independent critic of what it asked
        harness.app.state.workspace_models = lambda role: w.s.model
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="answer", answer="yes, before")
        await settle(harness)
        assert json.loads(sent(w.s.model, "q"))["check"] == "unchecked"
        (unchecked,) = _payloads(await records(harness, w.ws["id"]), "critic.answer_unchecked")
        assert unchecked["limitation"] == "not independently critiqued"


# ---- the agent settles, the researcher corrects ------------------------------------------------


async def test_the_agent_settles_role_and_timing_with_evidence_and_the_researcher_corrects(
    harness: Harness,
):
    given = {"columns": ["pdays"], "role": "measure", "measured": "before_outcome"}
    steps = [
        [function_call("data_describe_columns", {"items": [
            {**given, "meaning": "days since the last contact"}]}, call_id="bare")],
        [function_call("data_describe_columns", {"items": [
            {**given, "evidence": [{"ref": "column:pdays"}],
             "reason": "counted from an earlier contact"}]}, call_id="role")],
        [function_call("data_describe_columns", {"items": [
            {"columns": ["age"], "measured": "before_outcome", "rests_on": "researcher",
             "evidence": [{"ref": "message", "quote": "go"}]}]}, call_id="quoted")],
        [assistant_message("settled")],
    ]  # fmt: skip
    async with harness.client() as client:
        w = await ready(harness, client, steps)
        await at_phase(harness, w.ws["id"], "understand")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        settled = {"role": "measure", "sourced": False, "measured": "before_outcome",
                   "kept_as": "assumed"}  # fmt: skip
        for call in ("bare", "role"):
            assert json.loads(sent(w.s.model, call))["columns"] == {"pdays": settled}
        # words quoted name no record: a guess is never filed as theirs
        assert json.loads(sent(w.s.model, "quoted"))["columns"]["age"]["kept_as"] == "assumed"
        rows = await records(harness, w.ws["id"])
        assert _payloads(rows, "approval.requested") == []  # the agent settles; nobody waits
        (role,) = _payloads(rows, "role.settled")
        assert role["by"] == "agent:assistant" and role["evidence"] == [{"ref": "column:pdays"}]
        # with nobody's words cited the time is the agent's reading, and says so
        assert [x["status"] for x in _payloads(rows, "fact.stated")][:2] == ["assumed"] * 2

        corrected = await client.post(
            f"{w.base}/handoff/answers",
            json={"column": "pdays", "known_before": False, "reason": "after the call"},
            headers=w.s.headers,
        )
        assert corrected.status_code == 201, corrected.text
        made = corrected.json()["data"]
        assert made["answer"]["known_before"] is False and made["constraint"]["confirmed"]
        rows = await records(harness, w.ws["id"])
        said = _payloads(rows, "fact.stated")[-1]
        assert (said["status"], said["value"]) == ("said", "after_outcome")

        # the assistant is told the name of each message, and with it the words are theirs
        (wrote,) = [r for r in rows if r.kind == "turn.started" and r.payload.get("said") == "go"]
        async with harness.factory() as db:
            told = await upstream.note(db, await db.get(Workspace, wrote.workspace_id))
        assert f"record:data:{wrote.seq}: go" in told
        w.s.model.extend([
            [function_call("data_describe_columns", {"items": [
                {"columns": ["age"], "measured": "before_outcome", "rests_on": "researcher",
                 "evidence": [{"ref": f"record:data:{wrote.seq}"}]}]}, call_id="named")],
            [assistant_message("settled")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert json.loads(sent(w.s.model, "named"))["columns"]["age"]["kept_as"] == "said"


# ---- memory and a message during a turn ----------------------------------------------


async def test_the_second_turn_remembers_the_first_and_the_memory_holds_no_withheld_value(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client, steps=[
            [function_call("peek", {"column": "name", "why": "look"}, call_id="p")],
            [assistant_message("The peek was withheld; group a has 120 rows.")],
            [assistant_message("You asked about group a: 120 rows.")],
        ])  # fmt: skip
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"], text="How big is group a?")
        await turn(harness, client, s, ws["id"], sess["id"], text="What did I ask before?")
        second = json.dumps(s.model.last_call.input, ensure_ascii=False, default=str)
        assert "How big is group a?" in second and "group a has 120 rows" in second
        async with harness.factory() as db:
            items = list(await db.scalars(select(AgentMemoryItem.message_data)))
        assert items and "How big is group a?" in "".join(items)
        assert all(RAW_VALUE not in item for item in items)


async def test_a_message_sent_during_a_turn_reaches_its_next_call(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client, steps=[
            [function_call("slow", {"group": "a", "why": "count"}, call_id="s")],
            [function_call("drop_rows", {"dataset": "d", "rule": "age<0", "why": "clean"},
                           call_id="d")],
        ])  # fmt: skip
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        base = f"{s.base}/{ws['id']}/sessions/{sess['id']}"
        idle = await client.post(f"{base}/messages", json={"text": "hi"}, headers=s.headers)
        assert idle.status_code == 409
        started = await client.post(f"{base}/turns", json={"text": "go"}, headers=s.headers)
        assert started.status_code == 202
        await asyncio.wait_for(s.gate["started"].wait(), 10)
        queued = await client.post(
            f"{base}/messages", json={"text": "Also look at the city column"}, headers=s.headers
        )
        assert queued.status_code == 202, queued.text
        s.gate["release"].set()
        await settle(harness)
        first, second = s.model.calls
        assert "Also look at the city column" not in json.dumps(first.input, default=str)
        assert "Also look at the city column" in json.dumps(second.input, default=str)
        rows = await records(harness, ws["id"])
        (delivered,) = _payloads(rows, "user.message.delivered")
        assert delivered["text"] == "Also look at the city column"
        (asked,) = _payloads(rows, "approval.requested")
        assert asked["tool"] == "drop_rows"
        # while the card waits: kept, and read once the card is decided
        waits = await client.post(f"{base}/messages", json={"text": "Keep 0"}, headers=s.headers)
        assert waits.status_code == 202, waits.text
        s.model.extend([[assistant_message("done")]])
        decided = await client.post(
            f"{base}/approvals", json={"decisions": [{"call_id": "d", "approve": False}]},
            headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 202, decided.text
        await settle(harness)
        assert "Keep 0" in json.dumps(s.model.calls[2].input, default=str)


# ---- undo, and the researcher's own words before publishing ------------------------------------
