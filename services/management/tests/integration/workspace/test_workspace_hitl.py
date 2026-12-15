"""The researcher and the agent of a Workspace work together, through the API with scripted
models: a framed question refused when it lacks its context, explanation or recommendation; a
method that does not wait; the five responses (clarify asks again, defer blocks only what depends
on it, a question answered before is not asked again); the critic checking an answer of fact; the
agent settling a role and a timing with evidence, the researcher correcting; the conversation
remembered without a withheld value; a mode changed and a message sent during a turn; a step
undone in the Working Revision; and a publication in guided mode that needs the researcher's own
words."""

import asyncio
import json
from uuid import UUID

import httpx
import openai
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_agent.events import PREDICTION_QUESTION
from logos_dataset.dictionary import add_document
from sqlalchemy import select

from management.workspace.answer_check import open_text
from management.workspace.data.jobs import jobs_of
from management.workspace.models import AgentMemoryItem
from management.workspace.record import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    at_phase,
    make_object,
    records,
    settle,
    study,
    turn,
    verify,
    workspace,
)
from tests.integration.workspace.test_dataset_lifecycle import (
    SCORES,
    _approve,
    _intake,
    _opened,
    _publish,
    _step,
    _upload,
)
from tests.integration.workspace.test_workspace_data_agent import (
    ask,
    kinds,
    ready,
    script,
    sent,
)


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


# ---- the frame of a question ------------------------------------------------------------------


async def test_a_question_without_its_frame_is_refused_with_a_code_and_a_method_does_not_wait(
    harness: Harness,
):
    good = ask("Where does this data come from, and what is one row?", ["a bank's calls"])
    method = ask("How to read 999 in pdays?", ["as missing", "as a number"], kind="method")
    steps = [
        [function_call("ask_researcher", {**good, "context": {"seen": "", "refs": []}},
                       call_id="no_context")],
        [function_call("ask_researcher", {**good, "explanation": " "}, call_id="no_why")],
        [function_call("ask_researcher", {**good, "kind": "self_answerable"}, call_id="self")],
        [function_call("ask_researcher", method, call_id="method")],
        [assistant_message("I read 999 as missing; you may change it.")],
    ]  # fmt: skip
    async with harness.client() as client:
        w = await ready(harness, client, steps)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert _refusal(sent(w.s.model, "no_context"))["code"] == "missing_context"
        assert _refusal(sent(w.s.model, "no_why"))["code"] == "missing_explanation"
        found = _refusal(sent(w.s.model, "self"))
        assert found["code"] == "find_it_yourself" and found["sources"]
        chose = json.loads(sent(w.s.model, "method"))
        assert chose["response"] == "method" and chose["chosen"] == "as missing"
        rows = await records(harness, w.ws["id"])
        assert _payloads(rows, "approval.requested") == []  # nothing waited
        assert _payloads(rows, "ask.method_chosen")[0]["chosen"] == "as missing"
        assert _payloads(rows, "turn.finished")[-1]["status"] == "done"


# ---- the five responses -----------------------------------------------------------------------


async def test_defer_blocks_only_the_work_that_depends_on_the_question(harness: Harness):
    question = ask("Is the call's length known before you learn the result?", ["yes", "no"],
                   blocks=["data_settle_timing"])  # fmt: skip
    timing = {"column": "previous", "known_before": True, "reason": "contacts come first",
              "evidence_json": '[{"ref": "column:previous"}]'}  # fmt: skip
    steps = [
        [function_call("ask_researcher", question, call_id="q")],
        [function_call("data_settle_timing", {"items": [timing]}, call_id="blocked")],
        [function_call("data_documents", {}, call_id="other")],
        [assistant_message("I go on with the rest")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="defer")
        await settle(harness)
        assert json.loads(sent(w.s.model, "q"))["blocked"] == ["data_settle_timing"]
        assert "waits on a question the researcher left for later" in sent(w.s.model, "blocked")
        assert "documents" in json.loads(sent(w.s.model, "other"))
        rows = await records(harness, w.ws["id"])
        assert _payloads(rows, "ask.deferred")[0]["blocks"] == ["data_settle_timing"]
        assert not [r for r in rows if r.object_kind == "data.timinganswer"]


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
        assert back["response"] == "clarify" and "ask your question again" in back["next"]
        rows = await records(harness, w.ws["id"])
        asked = _payloads(rows, "approval.requested")
        assert [a["call_id"] for a in asked] == ["q1", "q2"]  # asked again, not refused
        await _decide(client, w, "q2", response="answer", answer="each row is one call")
        await settle(harness)
        assert json.loads(sent(w.s.model, "q2"))["answer"] == "each row is one call"

        # the next turn: the same question is refused with the answer already given
        script(harness, w, [
            [function_call("ask_researcher", question, call_id="q3")],
            [assistant_message("each row is one call, as you said")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        again = _refusal(sent(w.s.model, "q3"))
        assert again["code"] == "already_answered" and again["answer"] == "each row is one call"
        assert len(_payloads(await records(harness, w.ws["id"]), "approval.requested")) == 2


async def test_choose_names_an_option_and_the_answer_reaches_the_tool(harness: Harness):
    question = ask("Which unit is income in?", ["dong", "dollar"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("dong it is")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer="dong")
        await settle(harness)
        got = json.loads(sent(w.s.model, "q"))
        assert (got["response"], got["answer"]) == ("choose", "dong")
        (decided,) = _payloads(await records(harness, w.ws["id"]), "approval.decided")
        assert decided["response"] == "choose" and decided["answer"] == "dong"


async def test_a_decision_sent_while_the_ended_turn_saves_waits_for_the_save(
    harness: Harness, monkeypatch
):
    """The stream says the turn waits before the session is saved as waiting: a decision sent
    in between waits for the save instead of being refused."""
    from contextlib import asynccontextmanager

    from management.workspace import turns as turns_module

    question = ask("Which unit is income in?", ["dong", "dollar"])
    real, release = turns_module.study_writes, asyncio.Event()

    @asynccontextmanager
    async def held(app_state, workspace_id=None):
        running = turns_module.turns_of(app_state).running
        if any(r.runtime.outcome is not None for r in running.values()):
            await release.wait()  # the session's save, held until the decision is sent
        async with real(app_state, workspace_id) as db:
            yield db

    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("dong it is")],
        ])  # fmt: skip
        monkeypatch.setattr(turns_module, "study_writes", held)
        running = turns_module.turns_of(harness.app.state).running
        started = await client.post(
            f"{w.s.base}/{w.ws['id']}/sessions/{w.session['id']}/turns",
            json={"text": "go"},
            headers=w.s.headers,
        )
        assert started.status_code == 202, started.text
        for _ in range(500):
            if any(r.runtime.outcome is not None for r in running.values()):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("the turn's stream never ended")
        deciding = asyncio.create_task(_decide(client, w, "q", response="choose", answer="dong"))
        await asyncio.sleep(0.05)
        assert not deciding.done()  # it waits for the save, not refused
        release.set()
        await deciding
        await settle(harness)
        assert json.loads(sent(w.s.model, "q"))["answer"] == "dong"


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
                "evidence_json": json.dumps([{"ref": doc.sha256, "quote": "not in the text"}]),
                "why": "check"}, call_id="bad")],
            [function_call("critic_conclude", {
                "verdict": "contradicts",
                "text": "the documentation says the duration is not known before the call",
                "evidence_json": json.dumps([{"ref": doc.sha256,
                                              "quote": "The duration is not known before"}]),
                "why": "check"}, call_id="good")],
            [assistant_message("The answer contradicts the documentation.")],
            [function_call("critic_conclude", {
                "verdict": "consistent",
                "text": "the documentation says the duration is known only after the call",
                "evidence_json": json.dumps([{"ref": doc.sha256,
                                              "quote": "The duration is not known before"}]),
                "why": "check"}, call_id="holds")],
            [assistant_message("The new answer is consistent with the documentation.")],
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


async def test_an_answer_given_after_the_evidence_stands_and_is_never_asked_a_third_time(
    harness: Harness,
):
    text = "The duration is not known before a call is performed."
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [])
        doc = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(w.ws["id"]),
            lambda r: add_document(r, "names.txt", text, "upload"), Actor("user", None, None),
        )  # fmt: skip
        found = json.dumps([{"ref": doc.sha256, "quote": "The duration is not known before"}])

        def conclude(call_id):
            return [function_call("critic_conclude", {
                "verdict": "contradicts", "text": "the documentation says it is not known before",
                "evidence_json": found, "why": "check"}, call_id=call_id)]  # fmt: skip

        critic = ScriptedModel(
            [
                conclude("c1"),
                [assistant_message("contradicted")],
                conclude("c2"),
                [assistant_message("contradicted")],
            ]
        )
        critic.model = "critic-model"
        script(harness, w, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("Noted.")],
        ])  # fmt: skip
        models = {"assistant": w.s.model}
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else models["assistant"]
        )
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer="yes")
        await settle(harness)
        (first,) = _payloads(await records(harness, w.ws["id"]), "critic.answer_contradiction")
        again = ask("Shown the passage, is the length known before the call?", ["yes", "no"],
                    follows_check=first["check_id"])  # fmt: skip
        models["assistant"] = w.s.model = ScriptedModel([
            [function_call("ask_researcher", again, call_id="q2")],
            [assistant_message("Noted.")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q2", response="choose", answer="yes")
        await settle(harness)
        # checked again, and contradicted again: the record keeps it
        rows = await records(harness, w.ws["id"])
        assert len(_payloads(rows, "critic.answer_contradiction")) == 2
        told = await open_text(harness.app.state, UUID(w.ws["id"]))
        # but the agent is not sent back to ask a third time: the answer stands as a limitation
        assert "Ask the researcher again" not in told
        assert "do not ask it again; carry this as a limitation" in told


async def test_a_check_that_fails_leaves_the_answer_standing_and_says_it_was_not_checked(
    harness: Harness,
):
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("ok")],
        ])  # fmt: skip
        critic = ScriptedModel([])  # it has nothing to say: the run fails
        critic.model = "critic-model"
        assistant = w.s.model
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else assistant
        )
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer="yes")
        await settle(harness)
        assert json.loads(sent(assistant, "q"))["check"] == "checking"
        rows = await records(harness, w.ws["id"])
        (failed,) = _payloads(rows, "critic.answer_check_failed")
        assert failed["limitation"] == "not independently critiqued"
        assert await open_text(harness.app.state, UUID(w.ws["id"])) is None


async def test_a_critic_that_cannot_back_its_report_leaves_the_answer_unchecked_not_cleared(
    harness: Harness,
):
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("ok")],
        ])  # fmt: skip
        critic = ScriptedModel([
            [function_call("critic_conclude", {
                "verdict": "contradicts", "text": "the documentation says the opposite",
                "evidence_json": "[]", "why": "check"}, call_id="bad")],
            [assistant_message("The answer contradicts the documentation.")],
        ])  # fmt: skip
        critic.model = "critic-model"
        assistant = w.s.model
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else assistant
        )
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer="yes")
        await settle(harness)
        rows = await records(harness, w.ws["id"])
        assert _payloads(rows, "critic.answer_checked") == []  # never "no contradiction"
        (failed,) = _payloads(rows, "critic.answer_check_failed")
        assert failed["refusals"] == ["contradicts needs evidence"]
        assert failed["said"] == "The answer contradicts the documentation."
        assert failed["limitation"] == "not independently critiqued"


async def test_a_critic_that_stops_before_it_says_leaves_the_answer_unchecked(
    harness: Harness, monkeypatch
):
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("ok")],
        ])  # fmt: skip
        # it reads and reads: the safety net of its steps ends its turn ``incomplete``
        critic = ScriptedModel([
            [function_call("critic_documents", {"why": "look"}, call_id=f"r{i}")] for i in range(3)
        ])  # fmt: skip
        critic.model = "critic-model"
        assistant = w.s.model
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else assistant
        )
        monkeypatch.setattr("logos_agent.runtime.SAFETY_NET_TURNS", 2)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _decide(client, w, "q", response="choose", answer="yes")
        await settle(harness)
        rows = await records(harness, w.ws["id"])
        assert _payloads(rows, "critic.answer_checked") == []
        (failed,) = _payloads(rows, "critic.answer_check_failed")
        assert failed["status"] == "incomplete" and failed["refusals"] == []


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
    "steps",
    [
        # it says in words that nothing contradicts the answer, and never concludes
        [[assistant_message("Nothing in the documents contradicts the answer.")]],
        # it concludes with an argument missing: the call never runs
        [
            [
                function_call(
                    "critic_conclude", {"verdict": "consistent", "why": "check"}, call_id="c"
                )
            ],
            [assistant_message("Consistent.")],
        ],
        # its evidence names nothing the documents hold
        [
            [
                function_call(
                    "critic_conclude",
                    {
                        "verdict": "consistent",
                        "text": "fine",
                        "evidence_json": '[{"ref": "nowhere", "quote": "x"}]',
                        "why": "check",
                    },
                    call_id="c",
                )
            ],
            [assistant_message("Consistent.")],
        ],
    ],
    ids=["words_only", "missing_argument", "evidence_that_does_not_hold"],
)
async def test_an_answer_is_never_cleared_without_a_conclusion_code_checked(harness, steps):
    async with harness.client() as client:
        rows = await _check_with(harness, client, ScriptedModel(steps))
    assert _payloads(rows, "critic.answer_checked") == []
    (failed,) = _payloads(rows, "critic.answer_check_failed")
    assert failed["limitation"] == "not independently critiqued"


async def test_a_critic_whose_sources_do_not_settle_the_answer_says_what_is_missing(harness):
    critic = ScriptedModel([
        [function_call("critic_conclude", {"verdict": "insufficient", "why": "check",
                       "text": "no document says when the length is recorded"}, call_id="c")],
        [assistant_message("The documents do not settle it.")],
    ])  # fmt: skip
    async with harness.client() as client:
        rows = await _check_with(harness, client, critic)
    assert _payloads(rows, "critic.answer_checked") == []
    (unsettled,) = _payloads(rows, "critic.answer_unsettled")
    assert unsettled["text"] == "no document says when the length is recorded"
    assert await open_text(harness.app.state, rows[0].workspace_id) is None


async def test_without_an_independent_critic_the_answer_is_recorded_unchecked(harness: Harness):
    question = ask("Is the call's length known before the call?", ["yes", "no"])
    async with harness.client() as client:
        w = await ready(harness, client, [
            [function_call("ask_researcher", question, call_id="q")],
            [assistant_message("ok")],
        ])  # fmt: skip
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
    evidence = '[{"ref": "column:previous"}]'
    steps = [
        [function_call("data_propose_meaning", {"items": [{"column": "previous",
                       "meaning": "contacts", "role": "measure"}]}, call_id="m")],
        [function_call("data_confirm_role", {"column": "previous", "role": "measure",
                       "evidence_json": "[]", "reason": "x"}, call_id="bare")],
        [function_call("data_confirm_role", {"column": "previous", "role": "measure",
                       "evidence_json": evidence, "reason": "earlier contacts"}, call_id="role")],
        [function_call("data_settle_timing", {"items": [{"column": "previous",
                       "known_before": True, "evidence_json": evidence,
                       "reason": "before the campaign"}]}, call_id="time")],
        [assistant_message("settled")],
    ]  # fmt: skip
    async with harness.client() as client:
        w = await ready(harness, client, steps, mode="together")
        await at_phase(harness, w.ws["id"], "understand")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "settling needs evidence" in sent(w.s.model, "bare")
        assert json.loads(sent(w.s.model, "role")) == {"settled": {"n": 1}}
        assert json.loads(sent(w.s.model, "time"))["settled"] == {"n": 1}
        rows = await records(harness, w.ws["id"])
        assert _payloads(rows, "approval.requested") == []  # the agent settles; nobody waits
        (role,) = _payloads(rows, "role.settled")
        assert role["by"] == "agent:assistant" and role["evidence"] == [{"ref": "column:previous"}]
        assert _payloads(rows, "timing.settled")[0]["by"] == "agent:assistant"

        corrected = await client.post(
            f"{w.base}/handoff/answers",
            json={"column": "previous", "known_before": False, "reason": "after the call"},
            headers=w.s.headers,
        )
        assert corrected.status_code == 201, corrected.text
        answers = [r.payload["data"] for r in await records(harness, w.ws["id"])
                   if r.object_kind == "data.timinganswer"]  # fmt: skip
        assert [a["by"] for a in answers][0] == "agent:assistant"
        assert answers[-1]["by"] not in ("agent:assistant", None)
        assert answers[-1]["known_before"] is False


# ---- memory, the mode and a message during a turn ----------------------------------------------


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


async def test_a_mode_changed_and_a_message_sent_during_a_turn_reach_its_next_calls(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client, steps=[
            [function_call("slow", {"group": "a", "why": "count"}, call_id="s")],
            [function_call("drop_rows", {"dataset": "d", "rule": "age<0", "why": "clean"},
                           call_id="d")],
        ])  # fmt: skip
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"], mode="together")
        base = f"{s.base}/{ws['id']}/sessions/{sess['id']}"
        idle = await client.post(f"{base}/messages", json={"text": "hi"}, headers=s.headers)
        assert idle.status_code == 409
        started = await client.post(f"{base}/turns", json={"text": "go"}, headers=s.headers)
        assert started.status_code == 202
        await asyncio.wait_for(s.gate["started"].wait(), 10)
        changed = await client.post(
            f"{base}/mode", json={"mode": "guided", "reason": "I want to follow"},
            headers=s.headers,
        )  # fmt: skip
        assert changed.status_code == 200 and changed.json()["data"]["mode"] == "guided"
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
        (mode,) = _payloads(rows, "session.mode_changed")
        assert mode["from"] == "together" and mode["to"] == "guided" and mode["during_turn"]
        (delivered,) = _payloads(rows, "user.message.delivered")
        assert delivered["text"] == "Also look at the city column"
        (asked,) = _payloads(rows, "approval.requested")
        assert asked["tool"] == "drop_rows" and asked["question"] == PREDICTION_QUESTION
        assert kinds(rows).index("session.mode_changed") < kinds(rows).index("approval.requested")


class _DownModel(ScriptedModel):
    """A provider that answers 503 on every call, after the client's own retries."""

    def __init__(self) -> None:
        super().__init__([])
        self._client = type("Client", (), {"max_retries": 5})()

    def _down(self):
        request = httpx.Request("POST", "http://router.test/v1/chat/completions")
        return openai.InternalServerError(
            "Service Unavailable", response=httpx.Response(503, request=request), body=None
        )

    async def get_response(self, *args, **kwargs):
        raise self._down()

    async def stream_response(self, *args, **kwargs):
        raise self._down()
        yield  # pragma: no cover - an async generator that never yields


async def test_a_provider_down_interrupts_the_turn_and_continue_goes_on_from_its_summary(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        harness.app.state.workspace_models = lambda role: _DownModel()
        await turn(harness, client, s, ws["id"], sess["id"], text="Count group a")
        rows = await records(harness, ws["id"])
        (finished,) = _payloads(rows, "turn.finished")
        assert finished["status"] == "interrupted" and finished["reason"] == "provider_unavailable"
        assert finished["provider"]["status_code"] == 503 and finished["provider"]["attempts"] == 6
        back = ScriptedModel([[assistant_message("Group a has 120 rows.")]])
        harness.app.state.workspace_models = lambda role: back
        await turn(harness, client, s, ws["id"], sess["id"], text="tiếp tục")
        sent_text = json.dumps(back.last_call.input, ensure_ascii=False, default=str)
        assert "The turn before ended interrupted" in sent_text and "Count group a" in sent_text
        ends = [p["status"] for p in _payloads(await records(harness, ws["id"]), "turn.finished")]
        assert ends == ["interrupted", "done"]


# ---- undo, and the researcher's own words before publishing ------------------------------------


async def test_undoing_a_step_makes_a_new_revision_keeps_history_and_stales_what_depended(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"], "prepare_for_others")
        r = await _step(client, s, ws, 1, kind="to_missing", columns=["score"],
                        params={"values": [20], "reason": "invalid"})  # fmt: skip
        r = await _step(client, s, ws, r["number"], kind="clip", columns=["score"],
                        params={"upper": 14})  # fmt: skip
        r = await _step(client, s, ws, r["number"], kind="to_missing", columns=["city"],
                        params={"values": ["hue"], "reason": "invalid"})  # fmt: skip
        first, second, third = (step["id"] for step in r["steps"])
        built = await make_object(
            harness, ws["id"], "data.summary",
            based_on=[{"kind": "recipe", "id": r["object_id"], "version": r["number"]}],
        )  # fmt: skip
        url = f"{s.base}/{ws['id']}/data/revisions/{r['number']}/steps/{first}/undo"
        undone = await client.post(url, json={"reason": "20 is a real score"}, headers=s.headers)
        assert undone.status_code == 200, undone.text
        data = undone.json()["data"]
        assert data["removed"] == [first, second] and data["dependents"] == [second]
        assert [step["id"] for step in data["revision"]["steps"]] == [third]
        assert data["revision"]["number"] == r["number"] + 1
        rows = await records(harness, ws["id"])
        recipes = [x.version for x in rows if x.object_kind == "recipe" and x.payload.get("data")]
        assert recipes == list(range(1, r["number"] + 2))  # nothing is deleted
        (record,) = [x for x in rows if x.kind == "step.undone"]
        assert record.payload["reason"] == "20 is a real score"
        assert record.actor_kind == "user" and record.actor_user_id is not None
        assert record.created_at is not None
        stale = [x for x in rows if x.kind == "object.stale" and x.object_id == built["id"]]
        assert stale


async def test_guided_mode_needs_the_researchers_own_words_before_publishing(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"], "prepare_for_others")
        await agent_session(client, s, ws["id"], mode="guided")
        r = await _step(client, s, ws, 1, kind="to_missing", columns=["score"],
                        params={"values": [20], "reason": "invalid"})  # fmt: skip
        r = await _approve(client, s, ws, r)
        refused = await _publish(harness, client, s, ws, r["number"])
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "RESTATEMENT_REQUIRED"
        words = "Bản này coi 20 là thiếu; giới hạn: chưa kiểm chứng với người thu thập."
        await verify(harness, client, s, f"{s.base}/{ws['id']}/data")
        done = await client.post(
            f"{s.base}/{ws['id']}/data/revisions/{r['number']}/publish",
            json={"restatement": words}, headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 201, done.text
        (said,) = [x.payload for x in await records(harness, ws["id"])
                   if x.kind == "publish.restatement"]  # fmt: skip
        assert said["text"] == words and said["for_instructor"] is True
