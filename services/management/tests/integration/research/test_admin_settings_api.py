from uuid import UUID

import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from management.research.models import EngineSettingsRow, StageRun
from management.research.platform_settings import PlatformSettings, load_platform_settings
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

ENGINE = "/api/v1/admin/engines/hypothesis/settings"
PLATFORM = "/api/v1/admin/settings"
SCHEMA = {
    "type": "object",
    "properties": {
        "tone": {"type": "string", "default": "plain"},
        "max_words": {"type": "integer", "exclusiveMinimum": 0, "default": 100},
        "stage_max_tokens": {"type": "integer", "exclusiveMinimum": 0, "default": 2000000},
    },
}


@pytest.fixture
async def admin(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        fakes["hypothesis"].capabilities.settings_schema = SCHEMA
        async with harness.client() as client:
            session = await login(harness, client, uid="admin", email="admin@example.com")
            await bootstrap_admin(
                "admin@example.com", settings=harness.settings, session_factory=harness.factory
            )
            yield harness, client, session, mutation_headers(session["csrf_token"]), fakes


async def test_non_admin_is_forbidden(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        install_fake_engines(harness)
        async with harness.client() as client:
            await login(harness, client, uid="member", email="member@example.com")
            assert (await client.get(ENGINE)).status_code == 403
            assert (await client.get(PLATFORM)).status_code == 403


async def test_get_shows_schema_defaults_overrides_and_effective(admin):
    _, client, *_ = admin
    data = (await client.get(ENGINE)).json()["data"]
    assert data["schema"] == SCHEMA and data["overrides"] == {}
    assert (
        data["defaults"]
        == data["effective"]
        == {
            "tone": "plain",
            "max_words": 100,
            "stage_max_tokens": 2000000,
        }
    )


async def test_put_overrides_then_delete_resets(admin):
    harness, client, _, headers, _ = admin
    put = await client.put(ENGINE, json={"overrides": {"tone": "formal"}}, headers=headers)
    assert put.status_code == 200, put.text
    data = put.json()["data"]
    assert data["overrides"] == {"tone": "formal"}
    assert data["effective"]["tone"] == "formal" and data["effective"]["max_words"] == 100
    assert (await client.get(ENGINE)).json()["data"]["overrides"] == {"tone": "formal"}
    async with harness.factory() as db:
        actions = {a.action for a in await db.scalars(select(AuditEvent))}
        assert "engine_settings.updated" in actions

    reset = await client.delete(ENGINE, headers=headers)
    assert reset.status_code == 200 and reset.json()["data"]["overrides"] == {}
    async with harness.factory() as db:
        assert await db.get(EngineSettingsRow, "hypothesis") is None


@pytest.mark.parametrize(
    "bad",
    [{"nope": 1}, {"max_words": 0}, {"tone": 5}],
    ids=["unknown key", "out of range", "wrong type"],
)
async def test_put_invalid_overrides_is_422_and_stores_nothing(admin, bad):
    harness, client, _, headers, _ = admin
    response = await client.put(ENGINE, json={"overrides": bad}, headers=headers)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_SETTINGS"
    async with harness.factory() as db:
        assert await db.get(EngineSettingsRow, "hypothesis") is None


async def test_put_needs_csrf_and_a_known_engine(admin):
    _, client, _, headers, _ = admin
    assert (await client.put(ENGINE, json={"overrides": {}})).status_code == 403
    missing = "/api/v1/admin/engines/nope/settings"
    assert (await client.get(missing)).status_code == 404


async def test_a_new_stage_run_gets_defaults_plus_overrides_and_keeps_them(admin):
    harness, client, session, headers, fakes = admin
    await client.put(ENGINE, json={"overrides": {"tone": "formal"}}, headers=headers)
    project = await create_project(client, session)
    await seed_models(harness, session["user"]["id"])
    started = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
        },
        headers=headers,
    )
    assert started.status_code == 201, started.text
    expected = {"tone": "formal", "max_words": 100, "stage_max_tokens": 2000000}
    assert fakes["hypothesis"].requests[0].settings == expected
    async with harness.factory() as db:
        stage = await db.scalar(
            select(StageRun).where(StageRun.research_run_id == UUID(started.json()["data"]["id"]))
        )
        assert stage.config_snapshot["settings"] == expected

    # An admin change reaches new runs only: the stored snapshot stays as it was.
    await client.put(ENGINE, json={"overrides": {"tone": "casual"}}, headers=headers)
    async with harness.factory() as db:
        stage = await db.get(StageRun, stage.id)
        assert stage.config_snapshot["settings"]["tone"] == "formal"


async def test_platform_settings_round_trip(admin):
    harness, client, _, headers, _ = admin
    defaults = (await client.get(PLATFORM)).json()["data"]
    assert defaults == PlatformSettings().model_dump(mode="json")
    changed = {
        **defaults,
        "pi_critic_enabled": True,
        "max_iterations": 5,
        "run_max_token_budget": 50_000_000,
    }
    put = await client.put(PLATFORM, json=changed, headers=headers)
    assert put.status_code == 200, put.text
    again = (await client.get(PLATFORM)).json()["data"]
    assert again["pi_critic_enabled"] is True and again["max_iterations"] == 5
    async with harness.factory() as db:
        loaded = await load_platform_settings(db)
        assert loaded.run_max_token_budget == 50_000_000 and loaded.max_iterations == 5


@pytest.mark.parametrize(
    "bad",
    [
        {"max_iterations": 0},
        {"mystery": 1},
        {"run_default_token_budget": 99_000_000},
        {"run_budget_enforced": True},
    ],
    ids=["range", "unknown key", "default above max", "dropped USD switch"],
)
async def test_platform_settings_reject_bad_values(admin, bad):
    _, client, _, headers, _ = admin
    response = await client.put(PLATFORM, json=bad, headers=headers)
    assert response.status_code == 422
    assert (await client.get(PLATFORM)).json()["data"] == PlatformSettings().model_dump(mode="json")


async def test_a_saved_row_with_dropped_keys_still_loads(admin):
    from management.research.models import PlatformSettingsRow

    harness, *_ = admin
    async with harness.factory() as db:
        db.add(
            PlatformSettingsRow(
                id=1,
                values={
                    "max_iterations": 4,
                    "engine_health_interval_seconds": 30,
                    "engine_unreachable_alert_seconds": 600,
                    "run_default_budget_usd": "5",
                    "run_max_budget_usd": "20",
                    "run_budget_enforced": True,
                },
            )
        )
        await db.commit()
    async with harness.factory() as db:
        loaded = await load_platform_settings(db)
    assert loaded.max_iterations == 4
    budgets = (loaded.run_default_token_budget, loaded.run_max_token_budget)
    assert budgets == (30_000_000, 60_000_000)
    assert not hasattr(loaded, "engine_health_interval_seconds")


async def test_a_stored_override_the_engine_dropped_is_not_sent_not_shown_and_logged(admin, caplog):
    """The hypothesis engine lost its llm_* settings: an admin's saved value must not fail a run."""
    harness, client, session, headers, fakes = admin
    async with harness.factory() as db:
        db.add(
            EngineSettingsRow(
                engine_key="hypothesis", values={"tone": "formal", "llm_max_retries": 9}
            )
        )
        await db.commit()
    with caplog.at_level("WARNING", logger="management.research.platform_settings"):
        shown = (await client.get(ENGINE)).json()["data"]
    assert shown["overrides"] == {"tone": "formal"}
    assert shown["effective"] == {"tone": "formal", "max_words": 100, "stage_max_tokens": 2000000}
    assert "llm_max_retries" in caplog.text

    project = await create_project(client, session)
    await seed_models(harness, session["user"]["id"])
    caplog.clear()
    with caplog.at_level("WARNING", logger="management.research.platform_settings"):
        started = await client.post(
            f"{PROJECTS}/{project['id']}/runs",
            json={
                "problem": "Compare two retrieval methods",
                "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
                "domains": ["ml"],
            },
            headers=headers,
        )
    assert started.status_code == 201, started.text
    sent = fakes["hypothesis"].requests[0].settings
    assert sent == {"tone": "formal", "max_words": 100, "stage_max_tokens": 2000000}
    assert "llm_max_retries" in caplog.text
