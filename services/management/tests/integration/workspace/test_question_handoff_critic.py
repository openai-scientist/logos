"""The handoff runs an independent critic on the current record before writing Handed."""

import asyncio
import json

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Outcome, Role

from management.workspace.question import critic as critic_module
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import records, study, workspace


async def _ready(client, study_ctx, base):
    async def post(path, body):
        response = await client.post(f"{base}{path}", json=body, headers=study_ctx.headers)
        assert response.status_code == 201, response.text
        return response.json()["data"]

    await post("/purpose", {"use": "Choose which clients to contact"})
    question = await post("/questions", {
        "text": "How many clients subscribe?", "kind": "describe", "family": "describe",
        "sources": ["purpose"],
    })
    chosen = await post(f"/questions/{question['id']}/choose", {"reason": "serves the purpose"})
    progress = (await client.get(f"{base}/progress")).json()["data"]
    binding = next(p for p in progress["phases"] if p["key"] == "handoff")["output"][
        "purpose_fit_binding"
    ]
    await post("/decisions", {
        "stop": "purpose_fit", "subject": chosen["id"], "choice": "aligned",
        "response": "answer", "sources": ["purpose"], "expected_review": binding,
    })
    return chosen


def _critic(steps=None):
    if steps is None:
        steps = [
            [function_call("question_critic_read", {}, call_id="read")],
            [assistant_message("independent review complete")],
        ]
    model = ScriptedModel(steps)
    model.model = "independent-critic"
    return model


def _kinds(rows, kind):
    return [r for r in rows if r.object_kind == kind]


async def test_post_handoff_runs_critic_once_and_repeated_post_is_idempotent(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        preview = await client.get(f"{base}/handoff")
        assert preview.status_code == 200
        assert not _kinds(await records(harness, ws["id"]), "question.critique")

        same = await client.post(f"{base}/handoff", headers=s.headers)
        assert same.status_code == 409
        assert not _kinds(await records(harness, ws["id"]), "question.handed")

        independent = _critic()
        harness.app.state.workspace_models = lambda role: (
            independent if role == Role.CRITIC else s.model
        )
        first = await client.post(f"{base}/handoff", headers=s.headers)
        second = await client.post(f"{base}/handoff", headers=s.headers)
        assert first.status_code == second.status_code == 201
        delivered = json.dumps(independent.calls[1].input, ensure_ascii=False)
        assert "How many clients subscribe?" in delivered
        assert "Choose which clients to contact" in delivered
        assert "withheld:" not in delivered
        assert first.json()["data"]["sha256"] == second.json()["data"]["sha256"]
        rows = await records(harness, ws["id"])
        assert len(_kinds(rows, "question.critique")) == 1
        assert len(_kinds(rows, "question.handed")) == 1
        progress = (await client.get(f"{base}/progress")).json()["data"]
        check = next(p for p in progress["phases"] if p["key"] == "check")
        assert check["critique"] == "done" and check["critique_ready"] is True


async def test_two_concurrent_posts_append_one_critique_and_handoff(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        model = _critic()
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        replies = await asyncio.gather(*[
            client.post(f"{base}/handoff", headers=s.headers) for _ in range(2)
        ])
        assert [r.status_code for r in replies] == [201, 201]
        rows = await records(harness, ws["id"])
        assert len(_kinds(rows, "question.critique")) == 1
        assert len(_kinds(rows, "question.handed")) == 1


async def test_final_only_critic_does_not_certify_an_unread_record(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        model = _critic([[assistant_message("Looks fine without reading")]])
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        reply = await client.post(f"{base}/handoff", headers=s.headers)
        assert reply.status_code == 503
        rows = await records(harness, ws["id"])
        assert not _kinds(rows, "question.critique")
        assert not _kinds(rows, "question.handed")


async def test_missing_critic_refuses_without_writing(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
        reply = await client.post(f"{base}/handoff", headers=s.headers)
        assert reply.status_code == 409
        rows = await records(harness, ws["id"])
        assert not _kinds(rows, "question.critique")
        assert not _kinds(rows, "question.handed")


async def test_same_model_critic_refuses_without_writing(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        harness.app.state.workspace_models = lambda _role: s.model
        reply = await client.post(f"{base}/handoff", headers=s.headers)
        assert reply.status_code == 409
        rows = await records(harness, ws["id"])
        assert not _kinds(rows, "question.critique")
        assert not _kinds(rows, "question.handed")


async def test_critic_exception_refuses_without_writing(harness: Harness, monkeypatch):
    class FailingRuntime:
        def __init__(self, **_kwargs):
            pass

        async def run(self, _prompt):
            raise RuntimeError("synthetic model failure")

    monkeypatch.setattr(critic_module, "Runtime", FailingRuntime)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        model = _critic()
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        reply = await client.post(f"{base}/handoff", headers=s.headers)
        assert reply.status_code == 503
        rows = await records(harness, ws["id"])
        assert not _kinds(rows, "question.critique")
        assert not _kinds(rows, "question.handed")


@pytest.mark.parametrize(("status", "state"), [("failed", None), ("incomplete", None),
                                                  ("done", "resume")])
async def test_unfinished_runtime_never_records_done_critique(
    harness: Harness, monkeypatch, status, state
):
    class UnfinishedRuntime:
        def __init__(self, **_kwargs):
            pass

        async def run(self, _prompt):
            return Outcome(output="not a finished review", status=status, state=state)

    monkeypatch.setattr(critic_module, "Runtime", UnfinishedRuntime)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}/question"
        await _ready(client, s, base)
        model = _critic()
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        reply = await client.post(f"{base}/handoff", headers=s.headers)
        assert reply.status_code == 503
        rows = await records(harness, ws["id"])
        assert not _kinds(rows, "question.critique")
        assert not _kinds(rows, "question.handed")
