"""The agents of every Workspace run on the Platform's model profiles: the assistant on the stage
profile, the critic on the review profile, with the key opened by the server's SecretBox. A
project or a Workspace chooses among the models the Platform offers, and an open Run keeps the
ones it was opened with. The environment only fills the profiles of a first start."""

from __future__ import annotations

from uuid import UUID

import pytest
from logos_agent import Role

from management.configuration.agent_models import seed_profiles
from management.core.errors import APIError
from management.research.models import CredentialVersion, ModelProfile
from management.workspace.configuration import critic_of, model_config, model_of
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace


async def profiles(harness: Harness, *, revoke: str | None = None) -> None:
    box = harness.app.state.secret_box
    async with harness.factory() as db:
        for role, model, effort in (
            ("stage", "agent-model", "low"),
            ("review", "critic-model", "medium"),
        ):
            db.add(
                ModelProfile(
                    role=role, scope="global", provider="openai_compatible",
                    base_url="https://router.example.com/v1", model=model,
                    extra={"reasoning_effort": effort},
                )
            )  # fmt: skip
            db.add(
                CredentialVersion(
                    role=role, version=1,
                    ciphertext=None if revoke == role else box.seal({"api_key": f"key-{role}"}),
                    state="revoked" if revoke == role else "active",
                )
            )  # fmt: skip
        await db.commit()


async def _opened(harness: Harness, client, kind="question"):
    s = await study(harness, client)
    ws = await workspace(client, s, kind=kind)
    harness.app.state.workspace_models = None
    return s, ws


async def _set(client, s, url: str, version: int, **values):
    return await client.patch(
        url, json={"version": version, "set": {k.replace("__", "."): v for k, v in values.items()}},
        headers=s.headers,
    )  # fmt: skip


async def _allow(harness: Harness, *models: str, critic=()) -> None:
    from management.configuration import resolve, store

    async with harness.factory() as db:
        head = await store.head(db, "platform", "platform")
        await resolve.publish(
            db, "platform", "platform", parent_version=head.version if head else 0,
            set_={"agent.allowed_models": list(models), "critic.allowed_models": list(critic)},
            unset=[], user_id=None,
        )  # fmt: skip
        await db.commit()


@pytest.mark.parametrize("kind", ["data", "question", "design", "execution"])
async def test_every_kind_takes_the_stage_model_and_its_critic_the_review_model(
    harness: Harness, kind
):
    async with harness.client() as client:
        _, ws = await _opened(harness, client, kind)
    await profiles(harness)
    state, workspace_id = harness.app.state, UUID(ws["id"])
    assistant = await model_config(state, workspace_id, Role.ASSISTANT)
    critic = await model_config(state, workspace_id, Role.CRITIC)
    assert assistant is not None and critic is not None
    assert (assistant.model, assistant.api_key) == ("agent-model", "key-stage")
    assert (critic.model, critic.api_key) == ("critic-model", "key-review")
    assert (assistant.reasoning_effort, critic.reasoning_effort) == ("low", "medium")
    assert "key-stage" not in repr(assistant)  # the key never shows in a log line
    reviewer = await critic_of(state, workspace_id)
    assert (reviewer.name, reviewer.why) == ("critic-model", None)
    assert reviewer.settings is not None


async def test_a_revoked_key_gives_no_model(harness: Harness):
    async with harness.client() as client:
        _, ws = await _opened(harness, client)
    await profiles(harness, revoke="review")
    state, workspace_id = harness.app.state, UUID(ws["id"])
    assert (await critic_of(state, workspace_id)).why == "missing"
    assert await model_of(state, workspace_id, Role.ASSISTANT) is not None


async def test_an_open_run_keeps_its_model_and_the_next_one_takes_the_new_choice(harness: Harness):
    async with harness.client() as client:
        s, ws = await _opened(harness, client)
        await profiles(harness)
        await _allow(harness, "agent-fast", critic=["agent-fast"])
        state, workspace_id = harness.app.state, UUID(ws["id"])
        runs = f"{s.base}/{ws['id']}/runs"
        first = await client.post(runs, json={"title": "First"}, headers=s.headers)
        assert first.status_code == 201, first.text
        ran_on = first.json()["data"]["environment"]["models"]
        assert (ran_on["assistant"], ran_on["critic"]) == ("agent-model", "critic-model")

        url = f"{s.base}/{ws['id']}/configuration"
        refused = await _set(client, s, url, 0, agent__model="unknown")
        assert refused.status_code == 422 and "MODEL_NOT_OFFERED" in refused.text
        same = await _set(client, s, url, 0, agent__model="agent-fast", critic__model="agent-fast")
        assert same.status_code == 422 and "REVIEWER_SAME_AS_AGENT" in same.text
        saved = await _set(client, s, url, 0, agent__model="agent-fast", agent__effort="high")
        assert saved.status_code == 200, saved.text

        held = await model_config(state, workspace_id, Role.ASSISTANT)
        assert (held.model, held.reasoning_effort) == ("agent-model", "low")
        ended = await client.post(
            f"{runs}/{first.json()['data']['id']}/finish", headers=s.headers,
            json={"status": "stopped", "reason": "another model"},
        )  # fmt: skip
        assert ended.status_code == 200, ended.text
        second = await client.post(runs, json={"title": "Second"}, headers=s.headers)
        assert second.json()["data"]["environment"]["models"]["assistant"] == "agent-fast"
        taken = await model_config(state, workspace_id, Role.ASSISTANT)
        assert (taken.model, taken.reasoning_effort) == ("agent-fast", "high")

        # a model the Platform stops offering is said, never replaced in silence
        await _allow(harness)
        with pytest.raises(APIError, match="not offered"):
            await model_of(state, workspace_id, Role.ASSISTANT)


async def test_the_environment_fills_the_profiles_once(harness: Harness, monkeypatch):
    for name, value in {
        "LOGOS_AGENT_BASE_URL": "https://agent.test/v1",
        "LOGOS_AGENT_API_KEY": "first-key",
        "LOGOS_AGENT_MODEL": "first-model",
        "LOGOS_AGENT_CRITIC_MODEL": "first-critic",
        "LOGOS_AGENT_REASONING_EFFORT": "high",
        "LOGOS_AGENT_API": "chat",
    }.items():
        monkeypatch.setenv(name, value)
    async with harness.client() as client:
        _, ws = await _opened(harness, client)
    state, workspace_id = harness.app.state, UUID(ws["id"])
    await seed_profiles(harness.factory, state.secret_box)
    monkeypatch.setenv("LOGOS_AGENT_MODEL", "second-model")
    await seed_profiles(harness.factory, state.secret_box)
    agent = await model_config(state, workspace_id, Role.ASSISTANT)
    critic = await model_config(state, workspace_id, Role.CRITIC)
    assert (agent.model, agent.api_key, agent.reasoning_effort) == (
        "first-model", "first-key", "high")  # fmt: skip
    assert critic.model == "first-critic"


async def test_an_open_run_keeps_the_profiles_model_when_the_admin_changes_it(harness: Harness):
    from sqlalchemy import update

    async with harness.client() as client:
        s, ws = await _opened(harness, client)
        await profiles(harness)
        runs = f"{s.base}/{ws['id']}/runs"
        first = await client.post(runs, json={"title": "First"}, headers=s.headers)
        assert first.status_code == 201, first.text
        async with harness.factory() as db:
            await db.execute(
                update(ModelProfile).where(ModelProfile.role == "stage").values(model="agent-new")
            )
            await db.commit()
        state, workspace_id = harness.app.state, UUID(ws["id"])
        # the open Run goes on with the model it opened with, on the profile's endpoint and key
        held = await model_config(state, workspace_id, Role.ASSISTANT)
        assert (held.model, held.api_key) == ("agent-model", "key-stage")
        await client.post(
            f"{runs}/{first.json()['data']['id']}/finish", headers=s.headers,
            json={"status": "stopped", "reason": "new model"},
        )  # fmt: skip
        await client.post(runs, json={"title": "Second"}, headers=s.headers)
        assert (await model_config(state, workspace_id, Role.ASSISTANT)).model == "agent-new"
