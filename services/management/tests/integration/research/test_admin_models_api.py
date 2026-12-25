import json

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.configuration.agent_models import opened
from management.identity.bootstrap_admin import bootstrap_admin
from management.infra.secret_box import SecretBox
from management.research.models import CredentialVersion
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import code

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
        base_url="https://p.example/v1",
        model=model,
        api_key=key,
    )


async def test_non_admin_forbidden(harness):
    async with harness.client() as client:
        await login(harness, client, uid="member", email="member@example.com")
        assert (await client.get(MODELS)).status_code == 403
        assert (await client.get("/api/v1/admin/embedding")).status_code == 403


async def test_embedding_providers_keep_their_own_keys(harness):
    from management.papers.client import embedding_preference, provider_key
    from management.papers.models import PaperIndex

    tested = []

    def papers_service(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tested.append(body)
        if body["model"] == "wide-model":
            return httpx.Response(422, json={"detail": "wide-model gives 768 dimensions"})
        return httpx.Response(200, json={"latency_ms": 5, "model": body["model"]})

    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("papers-token")
    harness.app.state.papers_transport = httpx.MockTransport(papers_service)
    url = "/api/v1/admin/embedding"
    internal = "/api/v1/internal/papers/embedding"
    box = harness.app.state.secret_box
    async with harness.client() as client:
        auth = await admin_session(harness, client)
        headers = mutation_headers(auth["csrf_token"])
        info = (await client.get(url)).json()["data"]
        assert (info["provider"], info["model"], info["version"]) == ("huggingface", None, 0)
        providers = {p["id"]: p for p in info["providers"]}
        assert set(providers) == {"huggingface", "openai", "gemini", "jina", "openai_compatible"}
        assert "text-embedding-3-small" in providers["openai"]["models"]
        assert providers["openai_compatible"]["needs_base_url"]
        assert not any(p["key_configured"] for p in providers.values())

        wide = await client.put(
            url,
            json={"provider": "openai", "model": "wide-model", "version": 0, "api_key": "sk"},
            headers=headers,
        )
        assert wide.status_code == 503 and "768 dimensions" in wide.text
        no_url = await client.put(
            url, json={"provider": "openai_compatible", "model": "m", "version": 0}, headers=headers
        )
        assert no_url.status_code == 422

        saved = await client.put(
            url,
            json={
                "provider": "openai",
                "model": "text-embedding-3-small",
                "version": 0,
                "api_key": " sk-key ",
            },
            headers=headers,
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["data"]["version"] == 1 and "sk-key" not in saved.text
        assert tested[-1] == {
            "provider": "openai",
            "model": "text-embedding-3-small",
            "base_url": None,
            "api_key": "sk-key",
        }
        probe = await client.post(
            url + "/test",
            json={
                "provider": "openai_compatible",
                "model": "nomic-embed-text",
                "base_url": "http://ollama:11434/v1/",
            },
            headers=headers,
        )
        assert probe.status_code == 200 and tested[-1]["base_url"] == "http://ollama:11434/v1"
        info = (await client.get(url)).json()["data"]
        assert (info["provider"], info["model"]) == ("openai", "text-embedding-3-small")
        assert {p["id"] for p in info["providers"] if p["key_configured"]} == {"openai"}
        # The embedding-only key stays out of the integrations.
        assert (await client.get("/api/v1/admin/integrations")).json()["data"] == []
        hidden = await client.put(
            "/api/v1/admin/integrations/embedding_openai", json={"value": "x"}, headers=headers
        )
        assert hidden.status_code == 404
        hf = await client.put(
            "/api/v1/admin/integrations/huggingface", json={"value": "hf-key"}, headers=headers
        )
        assert hf.status_code == 200
        async with harness.factory() as db:
            assert (await embedding_preference(db))[1] == 1
            assert await provider_key(db, box, "openai") == "sk-key"

        for token in ({}, {"X-Papers-Token": "wrong"}):
            assert (await client.get(internal, headers=token)).status_code == 401
        served = await client.get(internal, headers={"X-Papers-Token": "papers-token"})
        assert served.json() == {
            "provider": "openai",
            "model": "text-embedding-3-small",
            "base_url": None,
            "keys": {"openai": "sk-key", "huggingface": "hf-key"},
            "unreadable": [],
        }
        # A key saved under another secret key counts as missing, and is named as unreadable.
        harness.app.state.secret_box = SecretBox(Fernet.generate_key().decode())
        served = await client.get(internal, headers={"X-Papers-Token": "papers-token"})
        assert (served.json()["keys"], served.json()["unreadable"]) == (
            {},
            ["huggingface", "openai"],
        )
        (listed,) = (await client.get("/api/v1/admin/integrations")).json()["data"]
        assert (listed["name"], listed["unreadable"]) == ("huggingface", True)
        info = (await client.get(url)).json()["data"]
        assert not any(p["key_configured"] for p in info["providers"])
        assert {p["id"] for p in info["providers"] if p["key_unreadable"]} == {
            "huggingface",
            "openai",
        }
        harness.app.state.secret_box = box
        stale = await client.put(
            url,
            json={"provider": "openai", "model": "text-embedding-3-small", "version": 0},
            headers=headers,
        )
        assert stale.status_code == 409
    async with harness.factory() as db:
        assert (await db.scalars(select(PaperIndex))).all() == []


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
        assert (await opened(db, harness.app.state.secret_box, "stage"))[1] == "model-secret"
        audit = list((await db.scalars(select(AuditEvent))).all())
        assert "model-secret" not in json.dumps([a.details for a in audit])


async def test_key_sealed_under_another_secret_key_names_the_model(harness):
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        await client.put(MODELS + "/stage", json=model_payload(), headers=headers)
        other = harness.app.state.secret_box = SecretBox(Fernet.generate_key().decode())
        tested = await client.post(MODELS + "/stage/test", headers=headers)
    assert code(tested) == (409, "MODEL_KEY_UNREADABLE")
    async with harness.factory() as db:
        assert await opened(db, other, "stage") is None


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
            assert (await opened(db, harness.app.state.secret_box, "stage"))[1] == "model-secret-2"

        revoked = await client.post(MODELS + "/stage/credentials/revoke", headers=headers)
        assert revoked.json()["data"]["state"] == "revoked"
        assert "model-secret" not in revoked.text
        assert (await client.get(MODELS)).json()["data"]["stage"]["has_api_key"] is False
        tested = await client.post(MODELS + "/stage/test", headers=headers)
        assert code(tested) == (409, "CREDENTIAL_UNAVAILABLE")
        assert tested.json()["error"]["reason"] == "CREDENTIAL_REVOKED"
    async with harness.factory() as db:
        assert await opened(db, harness.app.state.secret_box, "stage") is None


async def test_the_explore_role_is_set_tested_and_read_apart_from_the_agents_models(
    harness, provider
):
    async with harness.client() as client:
        session = await admin_session(harness, client)
        headers = mutation_headers(session["csrf_token"])
        before = (await client.get(MODELS)).json()["data"]
        assert before["explore"] is None and before["stage"] is None
        put = await client.put(
            MODELS + "/explore",
            json=model_payload("draft", "explore-secret"),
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


async def test_a_new_embedding_model_queues_documents_indexed_with_another(harness):
    from management.papers.models import PaperIndex
    from tests.integration.workspace.helpers import study
    from tests.integration.workspace.test_explore_document_context import _document

    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("papers-token")
    harness.app.state.papers_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"latency_ms": 5})
    )
    async with harness.client() as client:
        s = await study(harness, client)
        old, _ = await _document(harness, client, s, "old.txt", b"old", paper=True)
        same, _ = await _document(harness, client, s, "same.txt", b"same", paper=True)
        async with harness.factory() as db:
            rows = {str(r.project_file_id): r for r in (await db.scalars(select(PaperIndex)))}
            rows[same].pipeline_version = "docling-x-hf:org/small-384-v2"
            await db.commit()
        auth = await admin_session(harness, client)
        saved = await client.put(
            "/api/v1/admin/embedding",
            json={"provider": "huggingface", "model": "org/small", "version": 0},
            headers=mutation_headers(auth["csrf_token"]),
        )
        assert saved.json()["data"]["reindexing"] == 1
    async with harness.factory() as db:
        rows = {str(r.project_file_id): r for r in (await db.scalars(select(PaperIndex)))}
        assert rows[old].status == "queued" and rows[same].status == "searchable"
