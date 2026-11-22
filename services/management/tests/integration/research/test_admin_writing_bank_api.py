"""The admin pages for the writing bank: what the bank serves, with the admin's choices."""

import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from tests.fakes.writing_bank import FakeWritingBank
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers

BASE = "/api/v1/admin/writing-bank"
ESWA = "jr.eswa"
CONTEXT = "pt.eswa.empirical"


@pytest.fixture
async def admin(tmp_path):
    async with open_harness(tmp_path) as harness:
        bank = FakeWritingBank()
        harness.app.state.writing_bank = bank.client()
        async with harness.client() as client:
            session = await login(harness, client, uid="admin", email="admin@example.com")
            await bootstrap_admin(
                "admin@example.com", settings=harness.settings, session_factory=harness.factory
            )
            yield harness, client, mutation_headers(session["csrf_token"]), bank


async def _actions(harness) -> list[str]:
    async with harness.factory() as db:
        return [a.action for a in await db.scalars(select(AuditEvent))]


async def test_writing_bank_pages_are_for_platform_admins_only(tmp_path):
    async with open_harness(tmp_path) as harness:
        harness.app.state.writing_bank = FakeWritingBank().client()
        async with harness.client() as client:
            await login(harness, client, uid="member", email="member@example.com")
            assert (await client.get(f"{BASE}/status")).status_code == 403
            assert (await client.get(f"{BASE}/journals")).status_code == 403


async def test_without_a_key_the_status_says_not_configured_and_reads_answer_503(admin):
    harness, client, _, bank = admin
    harness.app.state.writing_bank = bank.client(key=None)
    status = (await client.get(f"{BASE}/status")).json()["data"]
    assert status["configured"] is False and status["reachable"] is False
    assert status["error_code"] == "WRITING_BANK_NOT_CONFIGURED"
    listing = await client.get(f"{BASE}/journals")
    assert listing.status_code == 503
    assert listing.json()["error"]["code"] == "WRITING_BANK_NOT_CONFIGURED"
    assert bank.requests == []


async def test_journals_are_listed_off_until_an_admin_enables_one(admin):
    _, client, _, _ = admin
    data = (await client.get(f"{BASE}/journals")).json()["data"]
    assert data["release"]["release"] == "2026.11.7" and data["stale"] is False
    eswa = next(item for item in data["items"] if item["id"] == ESWA)
    assert eswa["name"] == "Expert Systems with Applications"
    assert eswa["settings"]["enabled"] is False and eswa["settings"]["is_default"] is False
    # Every context counts as on until an admin turns one off.
    assert eswa["settings"]["enabled_contexts"] == eswa["contexts"]


async def test_a_journal_shows_its_contexts_each_on_by_default(admin):
    _, client, _, _ = admin
    data = (await client.get(f"{BASE}/journals/{ESWA}")).json()["data"]
    assert data["journal"]["id"] == ESWA
    assert data["contexts"] and all(c["settings"]["enabled"] for c in data["contexts"])
    assert all(c["settings"]["explicit"] is False for c in data["contexts"])


async def test_a_context_is_served_with_its_blueprint(admin):
    _, client, _, _ = admin
    data = (await client.get(f"{BASE}/journals/{ESWA}/contexts/{CONTEXT}")).json()["data"]
    assert data["context"]["id"] == CONTEXT
    assert data["blueprint"]["sections"]
    assert data["settings"]["enabled"] is True


async def test_an_unknown_journal_or_context_is_not_found(admin):
    _, client, headers, _ = admin
    missing = await client.get(f"{BASE}/journals/jr.nope")
    assert (
        missing.status_code == 404 and missing.json()["error"]["code"] == "WRITING_BANK_NOT_FOUND"
    )
    put = await client.put(
        f"{BASE}/journals/{ESWA}/contexts/pt.nope/settings",
        json={"enabled": False},
        headers=headers,
    )
    assert put.status_code == 404


async def test_switches_need_the_csrf_token(admin):
    _, client, _, _ = admin
    put = await client.put(f"{BASE}/journals/{ESWA}/settings", json={"enabled": True})
    assert put.status_code == 403


async def test_enabling_a_journal_and_choosing_a_default_are_stored_and_audited(admin):
    harness, client, headers, _ = admin
    put = await client.put(
        f"{BASE}/journals/{ESWA}/settings", json={"enabled": True}, headers=headers
    )
    assert put.status_code == 200, put.text
    assert put.json()["data"]["enabled"] is True and put.json()["data"]["updated_by"] == "Admin"
    default = await client.put(
        f"{BASE}/default", json={"journal_id": ESWA, "context_id": CONTEXT}, headers=headers
    )
    assert default.status_code == 200, default.text
    assert default.json()["data"] == {"journal_id": ESWA, "context_id": CONTEXT}
    status = (await client.get(f"{BASE}/status")).json()["data"]
    assert status["default"] == {"journal_id": ESWA, "context_id": CONTEXT}
    assert status["counts"]["enabled_journals"] == 1
    actions = await _actions(harness)
    assert "writing_bank.journal_updated" in actions and "writing_bank.default_updated" in actions


async def test_only_an_enabled_context_of_an_enabled_journal_can_be_the_default(admin):
    _, client, headers, _ = admin
    refused = await client.put(
        f"{BASE}/default", json={"journal_id": ESWA, "context_id": CONTEXT}, headers=headers
    )
    assert (
        refused.status_code == 409 and refused.json()["error"]["code"] == "WRITING_BANK_NOT_ENABLED"
    )
    half = await client.put(f"{BASE}/default", json={"journal_id": ESWA}, headers=headers)
    assert half.status_code == 422


async def test_turning_off_the_default_context_or_its_journal_clears_the_default(admin):
    _, client, headers, _ = admin
    await client.put(f"{BASE}/journals/{ESWA}/settings", json={"enabled": True}, headers=headers)
    choose = {"journal_id": ESWA, "context_id": CONTEXT}
    await client.put(f"{BASE}/default", json=choose, headers=headers)
    off = await client.put(
        f"{BASE}/journals/{ESWA}/contexts/{CONTEXT}/settings",
        json={"enabled": False},
        headers=headers,
    )
    assert off.json()["data"]["enabled"] is False and off.json()["data"]["explicit"] is True
    assert (await client.get(f"{BASE}/status")).json()["data"]["default"] is None

    await client.put(
        f"{BASE}/journals/{ESWA}/contexts/{CONTEXT}/settings",
        json={"enabled": True},
        headers=headers,
    )
    await client.put(f"{BASE}/default", json=choose, headers=headers)
    await client.put(f"{BASE}/journals/{ESWA}/settings", json={"enabled": False}, headers=headers)
    assert (await client.get(f"{BASE}/status")).json()["data"]["default"] is None


async def test_a_bank_that_goes_down_leaves_the_last_answer_on_screen_as_stale(admin):
    harness, client, headers, bank = admin
    assert (await client.get(f"{BASE}/journals")).status_code == 200
    bank.down = "refused"
    harness.app.state.writing_bank._asked_at = -1e9  # the release window has passed
    data = (await client.get(f"{BASE}/journals")).json()["data"]
    assert data["stale"] is True and data["items"]
    refresh = await client.post(f"{BASE}/refresh", headers=headers)
    assert (
        refresh.status_code == 502 and refresh.json()["error"]["code"] == "WRITING_BANK_UNAVAILABLE"
    )


async def test_refresh_reads_the_new_release_at_once(admin):
    harness, client, headers, bank = admin
    await client.get(f"{BASE}/journals")
    bank.publish("2026.11.8")
    refreshed = await client.post(f"{BASE}/refresh", headers=headers)
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["data"]["release"]["release"] == "2026.11.8"
    assert "writing_bank.refreshed" in await _actions(harness)


async def test_a_context_passes_on_the_techniques_the_bank_gives_it(admin):
    _, client, _, bank = admin
    url = f"{BASE}/journals/{ESWA}/contexts/{CONTEXT}"
    # A bank release cut before the library existed sends none.
    first = (await client.get(url)).json()["data"]
    assert first["techniques"] == [] and first["usage"] is None
    technique = {
        "id": "tq.cr-key-concepts-thread",
        "name": "Thread key concepts",
        "applies": {"anySection": True, "sections": [], "steps": []},
    }
    usage = {"contexts": 23, "cards": {"techniques/tq.cr-key-concepts-thread": 23}}
    bank.context_extra = {"techniques": [technique], "usage": usage}
    bank.publish("2026.11.8")
    await client.post(f"{BASE}/refresh", headers=admin[2])
    data = (await client.get(url)).json()["data"]
    assert data["techniques"] == [technique] and data["usage"] == usage


async def test_the_library_lists_the_banks_and_gives_one_entry_with_its_links(admin):
    _, client, _, _ = admin
    banks = (await client.get(f"{BASE}/library")).json()["data"]["items"]
    assert {"name": "techniques", "entries": 392} in banks
    rules = (await client.get(f"{BASE}/library/rules")).json()["data"]
    assert rules["collection"] == "rules" and rules["items"]
    card = (await client.get(f"{BASE}/library/rules/rule.cr.key-concepts-thread")).json()["data"]
    assert card["entry"]["id"] == "rule.cr.key-concepts-thread"
    assert any(
        link["relation"] == "uses_technique"
        and link["outgoing"]
        and link["other"]["collection"] == "techniques"
        for link in card["links"]
    )


async def test_the_checks_list_each_kind_with_its_severity(admin):
    _, client, _, _ = admin
    items = (await client.get(f"{BASE}/checks")).json()["data"]["items"]
    kinds = {item["id"]: item["severity"] for item in items}
    assert kinds["obligatory-moves"] == "error"
    assert kinds["causal-licence"] == "warning"


async def test_the_library_refuses_bad_names_and_unknown_entries(admin):
    _, client, _, _ = admin
    assert (await client.get(f"{BASE}/library/Rules")).status_code == 422
    assert (await client.get(f"{BASE}/library/rules/rule.nope")).status_code == 404
    assert (await client.get(f"{BASE}/library/no-such-bank")).status_code == 404


async def test_the_library_is_for_platform_admins_only(tmp_path):
    async with open_harness(tmp_path) as harness:
        harness.app.state.writing_bank = FakeWritingBank().client()
        async with harness.client() as client:
            await login(harness, client, uid="member", email="member@example.com")
            assert (await client.get(f"{BASE}/library")).status_code == 403
            assert (await client.get(f"{BASE}/checks")).status_code == 403
            assert (
                await client.get(f"{BASE}/library/rules/rule.cr.key-concepts-thread")
            ).status_code == 403
