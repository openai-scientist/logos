import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.configuration import store
from management.identity.bootstrap_admin import bootstrap_admin
from management.research.platform_settings import PlatformSettings, load_platform_settings
from tests.fakes.engines import engine_overrides, install_fake_engines
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers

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
        assert (await store.head(db, "engine", "hypothesis")).values == {}


async def test_platform_settings_round_trip(admin):
    harness, client, _, headers, _ = admin
    defaults = (await client.get(PLATFORM)).json()["data"]
    assert defaults == PlatformSettings().model_dump(mode="json")
    changed = {
        **defaults,
        "max_iterations": 5,
        "run_max_token_budget": 50_000_000,
    }
    put = await client.put(PLATFORM, json=changed, headers=headers)
    assert put.status_code == 200, put.text
    again = (await client.get(PLATFORM)).json()["data"]
    assert again["max_iterations"] == 5
    async with harness.factory() as db:
        loaded = await load_platform_settings(db)
        assert loaded.run_max_token_budget == 50_000_000 and loaded.max_iterations == 5

    # a setting a past release removed is accepted and ignored; any other unknown key is refused
    removed = await client.put(PLATFORM, json={**again, "signal_routes": []}, headers=headers)
    assert removed.status_code == 200 and "signal_routes" not in removed.json()["data"]
    unknown = await client.put(PLATFORM, json={**again, "no_such_key": 1}, headers=headers)
    assert unknown.status_code == 422
