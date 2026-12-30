"""The admin pages for the writing bank: what the bank serves, with the admin's choices."""

import pytest

from management.identity.bootstrap_admin import bootstrap_admin
from tests.fakes.writing_bank import FakeWritingBank
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers

BASE = "/api/v1/admin/writing-bank"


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


async def test_writing_bank_pages_are_for_platform_admins_only(tmp_path):
    async with open_harness(tmp_path) as harness:
        harness.app.state.writing_bank = FakeWritingBank().client()
        async with harness.client() as client:
            await login(harness, client, uid="member", email="member@example.com")
            for page in (
                "status", "journals", "library", "library/rules/rule.cr.key-concepts-thread",
                "checks",
            ):  # fmt: skip
                assert (await client.get(f"{BASE}/{page}")).status_code == 403, page
