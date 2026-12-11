"""Paid/manual smoke against a disposable migrated PostgreSQL and running paper service.

Set RUN_PAPERS_LIVE=1, PAPERS_SMOKE_DATABASE_URL (asyncpg), PAPERS_SMOKE_SERVICE_URL,
PAPERS_SERVICE_TOKEN, PAPERS_SMOKE_PDF and PAPERS_SMOKE_MODEL_ENV. The model env file contains
CHAT_BASE_URL, CHAT_API_KEY and CHAT_MODEL; values are never printed by this test.
"""

import asyncio
import os
from uuid import uuid4

import pytest
from dotenv import dotenv_values
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from management.core.config import Settings
from management.main import create_app
from management.papers.jobs import poll_once, profile_once
from tests.helpers.harness import CONNECTION_KEY, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_PAPERS_LIVE") != "1", reason="manual paid smoke"),
]


async def test_paper_upload_profile_and_question(tmp_path, monkeypatch):
    model = dotenv_values(os.environ["PAPERS_SMOKE_MODEL_ENV"])
    for target, key in (
        ("LOGOS_AGENT_BASE_URL", "CHAT_BASE_URL"),
        ("LOGOS_AGENT_API_KEY", "CHAT_API_KEY"),
        ("LOGOS_AGENT_MODEL", "CHAT_MODEL"),
    ):
        monkeypatch.setenv(target, model[key])
    url = os.environ["PAPERS_SMOKE_DATABASE_URL"]
    settings = Settings(
        _env_file=None,
        app_env="test",
        storage_backend="local",
        storage_local_root=str(tmp_path / "storage"),
        database_url=url,
        session_signing_secret="test-session-signing-secret-is-long-enough",
        connection_secret_key=CONNECTION_KEY,
        cors_allowed_origins="http://localhost:3000",
        papers_service_url=os.environ["PAPERS_SMOKE_SERVICE_URL"],
        papers_service_token=os.environ["PAPERS_SERVICE_TOKEN"],
        otp_resend_cooldown_seconds=0,
        otp_max_sends_per_hour=20,
    )
    engine = create_async_engine(url)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app = create_app(settings, engine=engine, session_factory=factory)
    harness = Harness(app, factory, settings)
    try:
        async with harness.client() as http:
            unique = uuid4().hex
            auth = await login(harness, http, uid=unique, email=f"{unique}@example.com")
            headers = mutation_headers(auth["csrf_token"])
            project = await create_project(http, auth)
            base = f"{PROJECTS}/{project['id']}"
            with open(os.environ["PAPERS_SMOKE_PDF"], "rb") as source:
                uploaded = await http.post(
                    f"{base}/files",
                    files={"file": ("paper.pdf", source, "application/pdf")},
                    headers=headers,
                )
            assert uploaded.status_code == 201, uploaded.text
            file_id = uploaded.json()["data"]["id"]
            confirmed = await http.put(
                f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
            )
            assert confirmed.status_code == 200
            for _ in range(120):
                await poll_once(app.state)
                items = (await http.get(f"{base}/papers")).json()["data"]["items"]
                item = next(item for item in items if item["project_file_id"] == file_id)
                if item["status"] in ("searchable", "ready", "failed"):
                    break
                await asyncio.sleep(5)
            assert item["status"] in ("searchable", "ready"), item
            await profile_once(app.state)
            profile = await http.get(f"{base}/papers/{file_id}/profile")
            assert profile.status_code == 200, profile.text
            session = await http.post(
                f"{base}/explore/sessions", headers=headers, json={"paper_file_ids": [file_id]}
            )
            assert session.status_code == 201, session.text
            ask = await http.post(
                f"{base}/explore/sessions/{session.json()['data']['id']}/ask",
                headers=headers,
                json={"question": "What is the research method?"},
            )
            assert ask.status_code == 201, ask.text
            answer = ask.json()["data"]["paper_answer"]
            assert answer["citations"] and not answer["not_found"]
    finally:
        await app.state.notification_hub.close()
        await app.state.invite_candidates_hub.close()
        await engine.dispose()
