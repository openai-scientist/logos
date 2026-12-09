"""The data chat's model fallback, session discovery, and question stream."""

import os

from agents.testing import assistant_message, function_call
from logos_agent import Role

from management.research.models import CredentialVersion, ModelProfile
from management.workspace.turns import resolved_model
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, open_stream, settle, study, workspace
from tests.integration.workspace.test_workspace_data_agent import ask, ready


def clear_agent_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("LOGOS_AGENT_"):
            monkeypatch.delenv(name)


async def test_profile_fallback_starts_turn_and_sessions_are_listed(harness: Harness, monkeypatch):
    clear_agent_env(monkeypatch)
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("done")]])
        ws = await workspace(client, s)
        other = await workspace(client, s, name="other")
        one = await agent_session(client, s, ws["id"])
        two = await agent_session(client, s, ws["id"], mode="guided")
        await agent_session(client, s, other["id"])
        listed = await client.get(f"{s.base}/{ws['id']}/sessions")
        assert listed.status_code == 200
        assert {item["id"] for item in listed.json()["data"]} == {one["id"], two["id"]}
        assert {item["mode"] for item in listed.json()["data"]} == {"together", "guided"}
        async with harness.factory() as db:
            db.add(
                ModelProfile(
                    role="stage",
                    scope="global",
                    provider="openai_compatible",
                    base_url="http://model.test/v1",
                    model="stage-model",
                )
            )
            db.add(
                CredentialVersion(
                    role="stage",
                    version=1,
                    state="active",
                    ciphertext=harness.app.state.secret_box.seal({"api_key": "dummy"}),
                )
            )
            await db.commit()
        harness.app.state.workspace_models = None
        seen = []

        def build(config):
            seen.append((config.base_url, config.model, config.api_key))
            return s.model

        monkeypatch.setattr("management.workspace.turns.build_model", build)
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{one['id']}/turns",
            json={"text": "go"},
            headers=s.headers,
        )
        assert response.status_code == 202, response.text
        await settle(harness)
        assert seen == [("http://model.test/v1", "stage-model", "dummy")]


async def test_missing_profile_refuses_without_server_error(harness: Harness, monkeypatch):
    clear_agent_env(monkeypatch)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        session = await agent_session(client, s, ws["id"])
        harness.app.state.workspace_models = None
        response = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/turns",
            json={"text": "go"},
            headers=s.headers,
        )
        assert response.status_code == 503, response.text
        assert "AGENT_UNAVAILABLE" in response.text


async def test_critic_uses_review_profile_only(harness: Harness, monkeypatch):
    clear_agent_env(monkeypatch)
    assert await resolved_model(harness.app.state, Role.CRITIC, optional=True) is None
    async with harness.factory() as db:
        db.add(
            ModelProfile(
                role="review",
                scope="global",
                provider="openai_compatible",
                base_url="http://review.test/v1",
                model="review-model",
            )
        )
        db.add(
            CredentialVersion(
                role="review",
                version=1,
                state="active",
                ciphertext=harness.app.state.secret_box.seal({"api_key": "dummy"}),
            )
        )
        await db.commit()
    monkeypatch.setattr("management.workspace.turns.build_model", lambda config: config)
    model = await resolved_model(harness.app.state, Role.CRITIC, optional=True)
    assert model.model == "review-model"


async def test_question_and_answer_on_stream(harness: Harness):
    question = ask("What is one row?", ["one client", "one call"])
    async with harness.client() as client:
        w = await ready(
            harness,
            client,
            [
                [function_call("ask_researcher", question, call_id="q1")],
                [assistant_message("thank you")],
            ],
            data=False,
        )
        url = f"{w.s.base}/{w.ws['id']}"
        async with open_stream(harness, client, f"{url}/events") as (_, stream):
            assert await stream.frame() == "retry: 3000"
            response = await client.post(
                f"{url}/sessions/{w.session['id']}/turns",
                json={"text": "help"},
                headers=w.s.headers,
            )
            assert response.status_code == 202
            found = []
            while True:
                _, item = await stream.record()
                found.append(item)
                if item["kind"] == "turn.finished":
                    break
            await settle(harness)
            approval = next(item for item in found if item["kind"] == "approval.requested")
            assert approval["payload"]["call_id"] == "q1"
            assert approval["payload"]["question"] == question["question"]
            assert approval["payload"]["options"] == question["options"]
            assert found[-1]["payload"]["status"] == "waiting_approval"
            response = await client.post(
                f"{url}/sessions/{w.session['id']}/approvals",
                json={
                    "decisions": [
                        {
                            "call_id": "q1",
                            "approve": True,
                            "response": "choose",
                            "answer": "one client",
                        }
                    ]
                },
                headers=w.s.headers,
            )
            assert response.status_code == 202, response.text
            later = []
            while True:
                _, item = await stream.record()
                later.append(item)
                if item["kind"] == "turn.finished":
                    break
            await settle(harness)
            decided = next(item for item in later if item["kind"] == "approval.decided")
            assert decided["payload"]["response"] == "choose"
            assert decided["payload"]["answer"] == "one client"
            assert later[-1]["payload"]["status"] == "done"
