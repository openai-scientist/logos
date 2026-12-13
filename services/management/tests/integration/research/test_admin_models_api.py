import json

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.core.errors import APIError
from management.identity.bootstrap_admin import bootstrap_admin
from management.infra.secret_box import SecretBox
from management.research.model_profiles import load_models
from management.research.models import CredentialVersion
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
        assert (await client.get("/api/v1/admin/embedding")).status_code == 403


async def test_embedding_preference_is_probed_and_versioned(harness, monkeypatch):
    from management.papers.client import embedding_preference
    from management.research.router import admin_models

    async def service(request, provider=None, api_key=None):
        if provider == "gemini":
            raise APIError(503, "EMBEDDING_UNAVAILABLE", "No provider key")
        if provider == "local":
            return {"latency_ms": 5}
        return {
            "default": "local",
            "models": {"local": "bge-small-en-v1.5", "gemini": "gemini-embedding-001"},
            "dimensions": 384,
            "gemini_configured": False,
        }

    monkeypatch.setattr(admin_models, "_embedding_service", service)
    url = "/api/v1/admin/embedding"
    async with harness.client() as client:
        auth = await admin_session(harness, client)
        headers = mutation_headers(auth["csrf_token"])
        assert (await client.get(url)).json()["data"]["version"] == 0
        body = {"provider": "gemini", "version": 0}
        assert (await client.put(url, json=body, headers=headers)).status_code == 503
        body["provider"] = "local"
        assert (await client.put(url, json=body, headers=headers)).status_code == 200
        assert (await client.put(url, json=body, headers=headers)).status_code == 409
        async with harness.factory() as db:
            assert await embedding_preference(db) == ("local", 1)
        assert (
            await client.post(url + "/test", json={"provider": "local"}, headers=headers)
        ).json()["data"]["latency_ms"] == 5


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
        sealed = list((await db.scalars(select(CredentialVersion))).all())
        assert sealed and all("model-secret" not in row.ciphertext for row in sealed)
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


async def test_a_new_key_supersedes_the_old_and_a_revoked_key_starts_nothing(harness):
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        for body in (model_payload(), model_payload(key="model-secret-2")):
            assert (await client.put(MODELS + "/stage", json=body, headers=headers)).is_success
        await client.put(MODELS + "/review", json=model_payload("review"), headers=headers)
        history = (await client.get(MODELS + "/stage/credentials")).json()["data"]
        assert [(v["version"], v["state"]) for v in history] == [(2, "active"), (1, "superseded")]
        async with harness.factory() as db:
            models = await load_models(db, harness.app.state.secret_box)
            assert models.stage.api_key.get_secret_value() == "model-secret-2"

        revoked = await client.post(MODELS + "/stage/credentials/revoke", headers=headers)
        assert revoked.json()["data"]["state"] == "revoked"
        assert "model-secret" not in revoked.text
        assert (await client.get(MODELS)).json()["data"]["stage"]["has_api_key"] is False
    async with harness.factory() as db:
        with pytest.raises(APIError) as refused:
            await load_models(db, harness.app.state.secret_box)
        assert (refused.value.code, refused.value.reason) == (
            "CREDENTIAL_UNAVAILABLE",
            "M09.CREDENTIAL_REVOKED",
        )


async def test_the_explore_role_is_set_tested_and_read_apart_from_the_research_models(
    harness, provider
):
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        before = (await client.get(MODELS)).json()["data"]
        assert before["explore"] is None and before["stage"] is None
        put = await client.put(
            MODELS + "/explore",
            json={**model_payload("draft", "explore-secret"), "base_url": "https://p.example/v1"},
            headers=headers,
        )
        assert put.status_code == 200, put.text
        data = (await client.get(MODELS)).json()["data"]
        assert data["explore"]["has_api_key"] and data["explore"]["credential_version"] == 1
        assert data["stage"] is None and data["review"] is None
        assert "explore-secret" not in put.text
        tested = await client.post(MODELS + "/explore/test", headers=headers)
        assert tested.json()["data"]["ok"] is True
        seen, _ = provider
        assert seen[-1].headers["authorization"] == "Bearer explore-secret"
        history = (await client.get(MODELS + "/explore/credentials")).json()["data"]
        assert [(v["version"], v["state"]) for v in history] == [(1, "active")]
    async with harness.factory() as db:
        # research runs still need stage and review; explore is not one of them
        with pytest.raises(APIError) as caught:
            await load_models(db, harness.app.state.secret_box)
    assert caught.value.code == "MODELS_NOT_CONFIGURED"


async def test_the_gemini_key_is_tested_sealed_and_given_only_to_the_papers_service(
    harness, monkeypatch
):
    from management.research.model_profiles import load_integrations
    from management.research.router import admin_models

    tested = []

    async def service(request, provider=None, api_key=None):
        if provider:
            tested.append((provider, api_key))
            if api_key == "bad-key":
                raise APIError(503, "EMBEDDING_UNAVAILABLE", "Embedding test failed")
            return {"latency_ms": 7}
        return {
            "default": "local",
            "models": {"local": "bge-small-en-v1.5", "gemini": "gemini-embedding-001"},
            "dimensions": 384,
            "gemini_configured": True,
            "gemini_key_source": "admin",
        }

    monkeypatch.setattr(admin_models, "_embedding_service", service)
    harness.settings.papers_service_token = SecretStr("papers-token")
    url = "/api/v1/admin/embedding"
    internal = "/api/v1/internal/papers/gemini-key"
    async with harness.client() as client:
        auth = await admin_session(harness, client)
        headers = mutation_headers(auth["csrf_token"])
        key_url = url + "/gemini-key"
        refused = await client.put(key_url, json={"api_key": "bad-key"}, headers=headers)
        assert refused.status_code == 503
        assert (await client.get(internal, headers={"X-Papers-Token": "papers-token"})).json() == {
            "api_key": None
        }
        saved = await client.put(key_url, json={"api_key": " gemini-key "}, headers=headers)
        assert saved.status_code == 200, saved.text
        assert "gemini-key" not in saved.text
        assert tested == [("gemini", "bad-key"), ("gemini", "gemini-key")]
        probe = await client.post(
            url + "/test", json={"provider": "gemini", "api_key": "other"}, headers=headers
        )
        assert probe.status_code == 200 and tested[-1] == ("gemini", "other")
        info = (await client.get(url)).json()["data"]
        assert info["gemini_key_source"] == "admin" and info["gemini_key_updated_at"]
        assert "gemini-key" not in json.dumps(info)
        listed = (await client.get("/api/v1/admin/integrations")).json()["data"]
        assert listed == []
        generic = await client.put(
            "/api/v1/admin/integrations/papers_gemini_api_key",
            json={"value": "x"},
            headers=headers,
        )
        assert generic.status_code == 404

        for token in ({}, {"X-Papers-Token": "wrong"}):
            assert (await client.get(internal, headers=token)).status_code == 401
        served = await client.get(internal, headers={"X-Papers-Token": "papers-token"})
        assert served.json() == {"api_key": "gemini-key"}
        async with harness.factory() as db:
            assert "papers_gemini_api_key" not in await load_integrations(
                db, harness.app.state.secret_box
            )

        removed = await client.delete(key_url, headers=headers)
        assert removed.json()["data"] == {"configured": False}
        served = await client.get(internal, headers={"X-Papers-Token": "papers-token"})
        assert served.json() == {"api_key": None}
