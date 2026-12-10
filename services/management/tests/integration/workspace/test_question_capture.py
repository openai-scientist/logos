"""Question agent prompts and researcher responses are retained on the Study Record."""

import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_question.objects import Decision, QuestionInteraction

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)

ASK = {
    "stop": "domain",
    "subject": "data",
    "question": "What is this data about?",
    "kind": "fact",
    "context": {"seen": "the data stage left the domain uncertain", "refs": []},
    "options": [
        {"label": "a bank's campaign", "consequence": "questions about calls", "recommended": True},
        {"label": "something else", "consequence": "describe only", "recommended": False},
    ],
    "explanation": "only you know what the data is about",
    "safe_default": "describe and explore only",
}


async def test_pending_purpose_review_does_not_approve_a_revised_purpose(harness: Harness):
    question = {
        **ASK,
        "stop": "purpose_fit",
        "subject": "placeholder",
        "question": "Does this question still serve your purpose?",
        "sources": ["purpose"],
        "options": [
            {"label": "aligned", "consequence": "may hand off", "recommended": True},
            {"label": "not_aligned", "consequence": "revise", "recommended": False},
        ],
        "safe_default": "not_aligned",
    }
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        made = await client.post(
            f"{base}/questions",
            json={"text": "How many joined?", "kind": "describe", "family": "describe",
                  "sources": ["purpose"]}, headers=s.headers,
        )  # fmt: skip
        assert made.status_code == 201, made.text
        chosen = await client.post(
            f"{base}/questions/{made.json()['data']['id']}/choose",
            json={"reason": "This is the goal"}, headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        question["subject"] = chosen.json()["data"]["id"]
        s.model._steps = ScriptedModel([
            [function_call("ask_researcher", question, call_id="fit")],
            [assistant_message("done")],
        ])._steps
        session = await agent_session(client, s, ws["id"])
        assert await turn(harness, client, s, ws["id"], session["id"]) is not None
        before = [
            QuestionInteraction.model_validate(row.payload["data"])
            for row in await records(harness, ws["id"])
            if row.object_kind == "question.questioninteraction"
        ]
        assert len(before) == 1 and before[0].reviewed_purpose
        revised = await client.post(
            f"{base}/purpose", json={"use": "Choose another service"}, headers=s.headers
        )
        assert revised.status_code == 201, revised.text
        approved = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "fit", "approve": True,
                                  "response": "choose", "answer": "aligned"}]},
            headers=s.headers,
        )  # fmt: skip
        assert approved.status_code == 202, approved.text
        await settle(harness)
        progress = (await client.get(f"{base}/progress")).json()["data"]
        handoff_phase = next(p for p in progress["phases"] if p["key"] == "handoff")
        assert handoff_phase["purpose_fit"] is False
        assert not [
            row for row in await records(harness, ws["id"])
            if row.object_kind == "question.decision"
            and row.payload["data"].get("stop") == "purpose_fit"
        ]


@pytest.mark.parametrize(
    ("response", "answer", "final"),
    [
        ("choose", "a bank's campaign", True),
        ("answer", "a bank's phone campaign", True),
        ("delegate", None, True),
        ("clarify", "What does the outcome column mean?", False),
        ("defer", None, False),
    ],
)
async def test_agent_prompt_and_response_are_captured_with_write_time_phase(
    harness: Harness, response: str, answer: str | None, final: bool
):
    steps = [[function_call("ask_researcher", ASK, call_id="q")], [assistant_message("thanks")]]
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        session = await agent_session(client, s, ws["id"])
        started = await turn(harness, client, s, ws["id"], session["id"])
        assert started is not None

        before = await records(harness, ws["id"])
        pending_rows = [r for r in before if r.object_kind == "question.questioninteraction"]
        assert len(pending_rows) == 1
        pending = QuestionInteraction.model_validate(pending_rows[0].payload["data"])
        assert pending.state == "asked" and pending.response is None
        assert pending.phase == "frame" and pending.by.startswith("agent:")
        assert pending.asked == ASK["question"]
        assert [option.label for option in pending.options] == [o["label"] for o in ASK["options"]]
        assert pending.recommended == ASK["options"][0]["label"]
        assert pending.explanation == ASK["explanation"]
        assert pending.safe_default == ASK["safe_default"]

        progress = (
            await client.get(f"{s.base}/{ws['id']}/question/progress", headers=s.headers)
        ).json()["data"]
        frame = next(p for p in progress["phases"] if p["key"] == "frame")
        assert any(
            item["data"]["state"] == "asked" and item["data"]["asked"] == ASK["question"]
            for item in frame["output"]["trail"]["proposed"]
            if item["kind"] == "questioninteraction"
        )

        phase = await client.post(
            f"{s.base}/{ws['id']}/question/phase",
            json={"to": "question", "summary": "framed the problem"},
            headers=s.headers,
        )
        assert phase.status_code == 201, phase.text

        payload = {"call_id": "q", "approve": True, "response": response}
        if answer is not None:
            payload["answer"] = answer
        if response in ("choose", "answer"):
            payload["own_reason"] = "This is the decision I need to make."
        approved = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [payload]},
            headers=s.headers,
        )
        assert approved.status_code == 202, approved.text
        await settle(harness)
        replay = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [payload]},
            headers=s.headers,
        )
        assert replay.status_code == 409, replay.text
        assert replay.json()["error"]["code"] == "NOTHING_WAITING"

        progress = (
            await client.get(f"{s.base}/{ws['id']}/question/progress", headers=s.headers)
        ).json()["data"]
        assert len(progress["phases"]) == 9
        for item in progress["phases"]:
            trail = item["output"]["trail"]
            assert set(trail) == {"proposed", "user_did", "output"}
            json.dumps(trail, allow_nan=False)
        response_phase = next(p for p in progress["phases"] if p["key"] == "question")
        actions = response_phase["output"]["trail"]["user_did"]
        action = next(
            a
            for a in actions
            if a["kind"] in ("decision", "selection", "interaction") and a["response"] == response
        )
        assert action["phase"] == "question"
        assert action["final"] is final
        assert action["data"]["response"] == response
        if response in ("choose", "answer"):
            assert action["data"]["own_reason"] == "This is the decision I need to make."
        back = await client.post(
            f"{s.base}/{ws['id']}/question/phase",
            json={
                "to": "frame",
                "summary": "Revisit the framing",
                "reason": "Check the frame again",
            },
            headers=s.headers,
        )
        assert back.status_code == 201, back.text
        after_back = (
            await client.get(f"{s.base}/{ws['id']}/question/progress", headers=s.headers)
        ).json()["data"]
        assert after_back["current"] == "frame"
        question_snapshot = next(s for s in after_back["summaries"] if s["phase"] == "question")
        snap_actions = question_snapshot["output"]["trail"]["user_did"]
        snap_action = next(a for a in snap_actions if a["response"] == response)
        assert snap_action["final"] is final and snap_action["phase"] == "question"
        json.dumps(question_snapshot["output"], allow_nan=False)

    rows = await records(harness, ws["id"])
    object_rows = [r for r in rows if r.kind == "object.committed"]
    prompts = [
        (r, QuestionInteraction.model_validate(r.payload["data"]))
        for r in object_rows
        if r.object_kind == "question.questioninteraction"
    ]
    decisions = [
        (r, Decision.model_validate(r.payload["data"]))
        for r in object_rows
        if r.object_kind == "question.decision"
    ]
    assert len(prompts) == (2 if response in ("clarify", "defer") else 1)
    prompt = prompts[0][1]
    assert prompt.state == "asked" and prompt.phase == "frame"
    assert prompt.by.startswith("agent:")

    if response in ("clarify", "defer"):
        followup_row, followup = next((r, p) for r, p in prompts if p.state == response)
        assert followup.phase == "question" and followup.by == str(followup_row.actor_user_id)
        assert followup.based_on == [prompt.id]
        assert followup.text == (answer or "")
        assert followup.response == response
        assert decisions == []  # an open response does not satisfy a final decision gate
    else:
        assert len(prompts) == 1 and len(decisions) == 1
        decision_row, decision = decisions[0]
        assert decision.phase == "question"  # phase at response write, after the prompt
        assert decision.by == str(decision_row.actor_user_id)
        assert decision.asked == ASK["question"] and decision.reason == ASK["question"]
        assert decision.based_on == [prompt.id]
        assert decision.response == response
        if response in ("choose", "answer"):
            assert decision.own_reason == "This is the decision I need to make."
        else:
            assert decision.own_reason == ""
            assert decision.known is False and decision.choice == ASK["safe_default"]


@pytest.mark.parametrize(
    "bad_context", [{"seen": "unclear"}, {"seen": "unclear", "refs": "purpose"}]
)
async def test_invalid_question_context_is_refused_without_capture(harness: Harness, bad_context):
    asked = {**ASK, "context": bad_context}
    steps = [
        [function_call("ask_researcher", asked, call_id="invalid")],
        [assistant_message("fix the context")],
    ]
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"])
    rows = await records(harness, ws["id"])
    assert not [r for r in rows if r.object_kind == "question.questioninteraction"]
    assert not [r for r in rows if r.object_kind == "question.decision"]


async def test_direct_decision_keeps_old_body_and_distinguishes_explicit_reason(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        moved = await client.post(
            f"{base}/phase", json={"to": "question", "summary": "start"}, headers=s.headers
        )
        assert moved.status_code == 201, moved.text

        old = await client.post(
            f"{base}/decisions",
            json={
                "stop": "goal",
                "subject": "study",
                "choice": "decide",
                "reason": "legacy reason",
            },
            headers=s.headers,
        )
        assert old.status_code == 201, old.text
        explicit = await client.post(
            f"{base}/decisions",
            json={"stop": "goal", "subject": "study", "choice": "decide", "reason": "legacy reason",
                  "own_reason": "explicit user reason", "asked": "why?", "phase": "frame"},
            headers=s.headers,
        )  # fmt: skip
        assert explicit.status_code == 201, explicit.text

        proposal = await client.post(
            f"{base}/questions",
            json={"text": "How many clients subscribe?", "kind": "describe", "family": "describe"},
            headers=s.headers,
        )
        assert proposal.status_code == 201, proposal.text
        selected = await client.post(
            f"{base}/questions/{proposal.json()['data']['id']}/choose",
            json={"reason": "legacy selection reason", "own_reason": "selection rationale"},
            headers=s.headers,
        )
        assert selected.status_code == 201, selected.text

    saved = [
        r.payload["data"]
        for r in await records(harness, ws["id"])
        if r.object_kind == "question.decision"
    ]
    assert len(saved) == 3
    assert saved[0]["reason"] == saved[0]["own_reason"] == "legacy reason"
    assert saved[1]["reason"] == "legacy reason"
    assert saved[1]["own_reason"] == "explicit user reason"
    assert saved[1]["asked"] == "why?"
    chosen = next(decision for decision in saved if decision["stop"] == "choose")
    assert chosen["reason"] == "legacy selection reason"
    assert chosen["own_reason"] == "selection rationale"
    assert all(decision["phase"] == "question" for decision in saved)


async def test_explicit_empty_own_reason_wins_over_legacy_reason(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        result = await client.post(
            f"{base}/decisions",
            json={"stop": "goal", "subject": "study", "choice": "decide", "reason": "legacy reason",
                  "own_reason": ""},
            headers=s.headers,
        )  # fmt: skip
        assert result.status_code == 201, result.text
    (saved,) = [
        r.payload["data"]
        for r in await records(harness, ws["id"])
        if r.object_kind == "question.decision"
    ]
    assert saved["reason"] == "legacy reason" and saved["own_reason"] == ""


@pytest.mark.parametrize("invalid_reason", [7, "x" * 4001])
async def test_direct_decision_rejects_invalid_own_reason(harness: Harness, invalid_reason):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        result = await client.post(
            f"{s.base}/{ws['id']}/question/decisions",
            json={"stop": "goal", "subject": "study", "choice": "decide",
                  "own_reason": invalid_reason},
            headers=s.headers,
        )  # fmt: skip
    assert result.status_code == 422, result.text


@pytest.mark.parametrize(
    ("choice", "known", "status"),
    [("safe default", False, 201), ("different choice", True, 422)],
)
async def test_direct_delegate_decision_requires_consistent_safe_default(
    harness: Harness, choice: str, known: bool, status: int
):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        result = await client.post(
            f"{s.base}/{ws['id']}/question/decisions",
            json={
                "stop": "goal",
                "subject": "study",
                "choice": choice,
                "known": known,
                "response": "delegate",
                "safe_default": "safe default",
            },
            headers=s.headers,
        )
        assert result.status_code == status, result.text


async def test_same_question_in_independent_sessions_creates_distinct_interactions(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("ask_researcher", ASK, call_id="q")],
                [assistant_message("done")],
            ],
        )
        harness.app.state.workspace_models = lambda _role: s.model
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        first = await agent_session(client, s, ws["id"])
        second = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], first["id"])
        s.model = ScriptedModel(
            [
                [function_call("ask_researcher", ASK, call_id="q")],
                [assistant_message("done")],
            ]
        )
        await turn(harness, client, s, ws["id"], second["id"])

    interactions = [
        QuestionInteraction.model_validate(r.payload["data"])
        for r in await records(harness, ws["id"])
        if r.object_kind == "question.questioninteraction"
    ]
    assert len(interactions) == 2
    assert [item.asked for item in interactions] == [ASK["question"], ASK["question"]]
    assert interactions[0].id != interactions[1].id
