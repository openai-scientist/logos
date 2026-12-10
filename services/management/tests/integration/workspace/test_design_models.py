"""The Design Workspace's agents run on the Platform's own model profiles when the server sets no
LOGOS_AGENT_* model: the assistant on the stage profile, the critic on the review profile, with
the key opened by the server's SecretBox. A revoked key gives no model; another Workspace kind
keeps the usual way."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import pytest
from logos_agent import Role

from management.research.models import CredentialVersion, ModelProfile
from management.workspace.design.models import platform_model
from management.workspace.turns import design_model
from tests.helpers.harness import Harness
from tests.helpers.identity import login

AGENT_ENV = ("LOGOS_AGENT_BASE_URL", "LOGOS_AGENT_API_KEY", "LOGOS_AGENT_MODEL")


async def _profiles(harness: Harness, user_id: str, *, revoke: str | None = None) -> None:
    box = harness.app.state.secret_box
    async with harness.factory() as db:
        for role, model, effort in (
            ("stage", "cx/gpt-6.1-terra", "low"),
            ("review", "cx/gpt-6-luna", "medium"),
        ):
            db.add(
                ModelProfile(
                    role=role,
                    scope="global",
                    provider="openai_compatible",
                    base_url="https://router.example.com/v1",
                    model=model,
                    extra={"reasoning_effort": effort},
                    updated_by_user_id=UUID(user_id),
                )
            )
            db.add(
                CredentialVersion(
                    role=role,
                    version=1,
                    ciphertext=None if revoke == role else box.seal({"api_key": f"key-{role}"}),
                    state="revoked" if revoke == role else "active",
                )
            )
        await db.commit()


@pytest.fixture
def no_agent_env(monkeypatch):
    for name in AGENT_ENV:
        monkeypatch.delenv(name, raising=False)


async def test_the_assistant_takes_the_stage_model_and_the_critic_the_review_model(
    harness: Harness, no_agent_env
):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
    await _profiles(harness, session["user"]["id"])
    state = harness.app.state
    state.workspace_models = None

    assistant = await platform_model(state, Role.ASSISTANT)
    critic = await platform_model(state, Role.CRITIC)
    assert assistant is not None and critic is not None
    assert (assistant.name, assistant.config.api_key) == ("cx/gpt-6.1-terra", "key-stage")
    assert (critic.name, critic.config.api_key) == ("cx/gpt-6-luna", "key-review")
    assert assistant.config.reasoning_effort == "low" and critic.config.reasoning_effort == "medium"
    assert "key-stage" not in repr(assistant.config)  # the key never shows in a log line

    model, settings = await design_model(state, SimpleNamespace(kind="design"), Role.ASSISTANT)
    assert model is not None and model.model == "cx/gpt-6.1-terra"
    assert settings is not None
    # another Workspace kind keeps its own way
    assert await design_model(state, SimpleNamespace(kind="data"), Role.ASSISTANT) == (None, None)


async def test_a_revoked_key_gives_no_model(harness: Harness, no_agent_env):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
    await _profiles(harness, session["user"]["id"], revoke="review")
    state = harness.app.state
    state.workspace_models = None
    assert await platform_model(state, Role.CRITIC) is None
    assert await platform_model(state, Role.ASSISTANT) is not None
