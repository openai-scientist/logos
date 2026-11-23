"""The language a project is read in reaches every engine with the run request: a stage writes
what the researcher reads in it, and keeps what the code reads back in English."""

import pytest

from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


@pytest.mark.parametrize("language", ["vi", "en", None])
async def test_the_engine_is_asked_in_the_language_of_the_project(tmp_path, language):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            headers = mutation_headers(session["csrf_token"])
            if language is not None:
                saved = await client.patch(
                    f"{PROJECTS}/{project['id']}/settings/general",
                    json={"version": 0, "values": {"language": language}},
                    headers=headers,
                )
                assert saved.status_code == 200, saved.text
            await seed_models(harness, session["user"]["id"])
            created = await client.post(
                f"{PROJECTS}/{project['id']}/runs",
                json={
                    "problem": "Số giờ tự học liên quan thế nào đến điểm thi?",
                    "intent": {"kind": "explain", "text": "Hiểu điều gì giúp điểm thi cao hơn"},
                    "domains": ["education"],
                    "interaction_mode": "light",
                },
                headers=headers,
            )
            assert created.status_code == 201, created.text
        requests = [r for fake in fakes.values() for r in fake.requests]
        # a project that chose no language is read in the language of its problem (Vietnamese here)
        assert [r.language for r in requests] == [language or "vi"]
        assert requests[0].to_wire()["language"] == (language or "vi")
