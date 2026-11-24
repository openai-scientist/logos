import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers

USERS = "/api/v1/users"
AUTH = "/api/v1/auth"


async def _admin(harness: Harness, client) -> dict[str, str]:
    session = await login(harness, client, uid="pa", email="pa@example.com")
    await bootstrap_admin(
        "pa@example.com", settings=harness.settings, session_factory=harness.factory
    )
    return mutation_headers(session["csrf_token"])


@pytest.mark.asyncio
async def test_admin_sends_the_same_details_again(harness: Harness) -> None:
    async with harness.client() as admin:
        headers = await _admin(harness, admin)
        quiet = await admin.post(
            USERS, json={"email": "dat@example.com", "send_email": False}, headers=headers
        )
        user_id = quiet.json()["data"]["id"]
        assert harness.emails.sent == []

        # The first mail of an account created without one; no cooldown applies yet.
        first = await admin.post(f"{USERS}/{user_id}/invite", headers=headers)
        assert first.status_code == 200, first.text
        data = first.json()["data"]
        assert data["invite_email_sent"] is True
        assert data["invite_sent_at"] is not None
        (message,) = harness.emails.sent
        assert message["to"] == "dat@example.com"
        assert "Email: dat@example.com\n" in message["text"]
        # No link is put in the mail when the frontend address is not configured.
        assert "Sign-in page:" not in message["text"]

        too_soon = await admin.post(f"{USERS}/{user_id}/invite", headers=headers)
        assert too_soon.status_code == 429
        assert too_soon.json()["error"]["code"] == "INVITE_COOLDOWN"
        assert 1 <= int(too_soon.headers["retry-after"]) <= 60
        assert len(harness.emails.sent) == 1

        harness.settings.invite_resend_cooldown_seconds = 0
        second = await admin.post(f"{USERS}/{user_id}/invite", headers=headers)
        assert second.status_code == 200
        assert len(harness.emails.sent) == 2
        assert harness.emails.sent[1]["text"] == message["text"]

    async with harness.factory() as db:
        events = (
            await db.scalars(select(AuditEvent).where(AuditEvent.action == "user.invite_sent"))
        ).all()
    assert len(events) == 2
    assert {event.resource_id for event in events} == {user_id}
