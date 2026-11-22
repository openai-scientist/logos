from uuid import UUID

import pytest

from management.projects.settings_service import patch_section
from management.research.admission import engine_overrides_of_run
from management.research.platform_settings import (
    PlatformSettings,
    effective_engine_settings,
    load_platform_settings,
    save_engine_overrides,
    save_platform_settings,
)
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

RUN = {
    "problem": "Compare two retrieval methods",
    "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
    "domains": ["ml"],
    "interaction_mode": "light",
}


async def _publish_platform(harness, user_id, **values):
    async with harness.factory() as db:
        current = await load_platform_settings(db)
        await save_platform_settings(
            db, PlatformSettings.model_validate(current.model_dump() | values), user_id
        )
        await db.commit()


async def test_the_platform_ceiling_wins_and_the_snapshot_stays_as_admitted(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        install_fake_engines(harness)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            user_id = UUID(session["user"]["id"])
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            async with harness.factory() as db:
                await patch_section(
                    db,
                    project_id=UUID(project["id"]),
                    section="runs",
                    version=0,
                    values={"token_budget": 50_000_000},
                    actor_user_id=user_id,
                    request_id=None,
                )
                await db.commit()
            await _publish_platform(harness, user_id, run_max_token_budget=40_000_000)
            async with harness.factory() as db:
                await save_engine_overrides(db, "hypothesis", {"rounds": 3}, user_id)
                await db.commit()

            created = await client.post(
                f"{PROJECTS}/{project['id']}/runs",
                json=RUN,
                headers=mutation_headers(session["csrf_token"]),
            )
            assert created.status_code == 201, created.text
            run = created.json()["data"]
            assert run["token_budget"] == 40_000_000
            url = f"{PROJECTS}/{project['id']}/runs/{run['id']}/config-snapshot"
            admitted = (await client.get(url)).json()["data"]
            assert admitted["versions"] == {
                "platform": 1,
                "project": 1,
                "engine:hypothesis": 1,
            }
            assert admitted["values"]["engines"] == {"hypothesis": {"rounds": 3}}
            assert admitted["capped"] == {
                "runs.token_budget": {"set": 50_000_000, "ceiling": 40_000_000}
            }
            assert admitted["values"]["project"]["runs"]["token_budget"] == 40_000_000

            await _publish_platform(harness, user_id, max_iterations=1)
            assert (await client.get(url)).json()["data"] == admitted

            # A later engine change reaches new runs only: this run's stages keep what it admitted.
            schema = {"type": "object", "properties": {"rounds": {"type": "integer", "default": 1}}}
            async with harness.factory() as db:
                await save_engine_overrides(db, "hypothesis", {"rounds": 9}, user_id)
                await db.commit()
                admitted_overrides = await engine_overrides_of_run(
                    db, UUID(run["id"]), "hypothesis"
                )
                settings = await effective_engine_settings(
                    db, "hypothesis", schema, admitted_overrides
                )
            assert settings == {"rounds": 3}


@pytest.mark.parametrize(
    ("problem", "saved_general", "language"),
    [
        ("So sánh hai phương pháp truy xuất thông tin", False, "vi"),
        ("So sánh hai phương pháp truy xuất thông tin", True, "en"),
        ("Compare two retrieval methods on recall", False, "en"),
    ],
)
async def test_a_project_that_never_chose_a_language_reads_in_its_problem_language(
    tmp_path, problem, saved_general, language
):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        install_fake_engines(harness)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            if saved_general:
                async with harness.factory() as db:
                    await patch_section(
                        db,
                        project_id=UUID(project["id"]),
                        section="general",
                        version=0,
                        values={"timezone": "Europe/Paris"},
                        actor_user_id=UUID(session["user"]["id"]),
                        request_id=None,
                    )
                    await db.commit()
            created = await client.post(
                f"{PROJECTS}/{project['id']}/runs",
                json=RUN | {"problem": problem, "intent": {"kind": "compare", "text": problem}},
                headers=mutation_headers(session["csrf_token"]),
            )
            assert created.status_code == 201, created.text
            run = created.json()["data"]
            url = f"{PROJECTS}/{project['id']}/runs/{run['id']}/config-snapshot"
            admitted = (await client.get(url)).json()["data"]
            assert admitted["values"]["project"]["general"]["language"] == language
