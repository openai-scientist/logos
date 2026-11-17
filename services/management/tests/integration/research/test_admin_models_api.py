import json

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.core.errors import APIError
from management.identity.bootstrap_admin import bootstrap_admin
from management.infra.secret_box import SecretBox
from management.research.model_profiles import load_models
from management.research.models import ModelProfile
from tests.helpers.identity import login, mutation_headers

MODELS = "/api/v1/admin/models"


async def admin_session(harness, client):
    session = await login(harness, client, uid="admin", email="admin@example.com")
    await bootstrap_admin(
        "admin@example.com", settings=harness.settings, session_factory=harness.factory
    )
    return session


def model_payload(model="draft", key="model-secret"):
    return dict(
        provider="openai_compatible",
        model=model,
        api_key=key,
    )


async def test_non_admin_forbidden(harness):
    async with harness.client() as client:
        await login(harness, client, uid="member", email="member@example.com")
        assert (await client.get(MODELS)).status_code == 403


async def test_put_and_get_hides_key_and_secret_not_in_audit(harness):
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        put = await client.put(MODELS + "/stage", json=model_payload(), headers=headers)
        assert put.status_code == 200, put.text
        response = await client.get(MODELS)
        assert response.json()["data"]["stage"]["has_api_key"]
        assert "model-secret" not in put.text + response.text
        assert (
            await client.put(MODELS + "/review", json=model_payload("review"), headers=headers)
        ).status_code == 200
    async with harness.factory() as db:
        profiles = list((await db.scalars(select(ModelProfile))).all())
        assert all("model-secret" not in row.api_key_encrypted for row in profiles)
        models = await load_models(db, harness.app.state.secret_box)
        assert models.stage.api_key.get_secret_value() == "model-secret"
        audit = list((await db.scalars(select(AuditEvent))).all())
        assert "model-secret" not in json.dumps([a.details for a in audit])


async def test_key_sealed_under_another_secret_key_names_the_model(harness):
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        await client.put(MODELS + "/stage", json=model_payload(), headers=headers)
        await client.put(MODELS + "/review", json=model_payload("review"), headers=headers)
    async with harness.factory() as db:
        with pytest.raises(APIError) as caught:
            await load_models(db, SecretBox(Fernet.generate_key().decode()))
    assert caught.value.status_code == 409
    assert caught.value.code == "MODEL_KEY_UNREADABLE"


@pytest.fixture
def provider(monkeypatch):
    """A fake OpenAI-compatible provider: records each request, answers with `reply`."""
    from management.research.router import admin_models

    seen: list[httpx.Request] = []
    reply = {"status": 200, "json": {"choices": [{"message": {"content": "OK"}}]}}
    real = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(reply["status"], json=reply["json"])

    monkeypatch.setattr(
        admin_models.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    return seen, reply


async def test_model_test_explains_a_refused_key_without_echoing_it(harness, provider):
    _, reply = provider
    reply["status"], reply["json"] = 401, {"error": {"message": "Bad key typed-secret here"}}
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        response = await client.post(
            MODELS + "/review/test",
            json={"base_url": "https://p.example/v1", "model": "m", "api_key": "typed-secret"},
            headers=headers,
        )
    data = response.json()["data"]
    assert data["ok"] is False
    assert data["message"].startswith("The provider refused the API key.")
    assert "typed-secret" not in response.text
