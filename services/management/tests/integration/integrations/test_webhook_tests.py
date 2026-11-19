import hashlib
import json
from uuid import UUID

import pytest

from management.integrations.models import ProjectIntegration
from management.integrations.sender import SendResult
from tests.helpers.audit import audit_events, every_audit_detail
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import MISSING, PROJECTS, code, create_project

SLACK = "https://hooks.slack.com/services/T000/B000/secretTOKEN9876"
DISCORD = "https://discord.com/api/webhooks/123456789/discordSECRETabcd"


async def setup(harness: Harness, client, *, name: str = "Study A"):
    session = await login(harness, client, uid="owner", email="owner@example.com")
    project = await create_project(client, session, name=name)
    return session, project, f"{PROJECTS}/{project['id']}/integrations"


@pytest.mark.asyncio
async def test_draft_test_posts_a_message_that_does_not_name_the_project(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session, project, base = await setup(harness, client, name="Secret Study")
        headers = mutation_headers(session["csrf_token"])
        response = await client.post(
            f"{base}/test", json={"provider": "discord", "webhook_url": DISCORD}, headers=headers
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"] == {"ok": True, "error": None}
        [(provider, url, payload)] = harness.webhooks.sent
        assert (provider, url) == ("discord", DISCORD)
        assert payload["allowed_mentions"] == {"parse": []}
        assert "Secret Study" not in str(payload)

        bad = await client.post(
            f"{base}/test", json={"provider": "slack", "webhook_url": DISCORD}, headers=headers
        )
        assert code(bad) == (422, "INTEGRATION_URL_INVALID")
        assert len(harness.webhooks.sent) == 1

    [event] = await audit_events(harness, "integration.tested")
    assert event.details == {
        "provider": "discord",
        "url_sha256": hashlib.sha256(DISCORD.encode()).hexdigest(),
    }
    assert "discordSECRET" not in await every_audit_detail(harness)


@pytest.mark.asyncio
async def test_saved_test_reports_failure_without_touching_the_integration(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session, project, base = await setup(harness, client)
        headers = mutation_headers(session["csrf_token"])
        created = await client.post(
            base,
            json={
                "provider": "slack",
                "name": "Team <!channel>",
                "webhook_url": SLACK,
                "events": ["run.finished"],
            },
            headers=headers,
        )
        integration_id = created.json()["data"]["id"]
        async with harness.factory() as db:
            row = await db.get(ProjectIntegration, UUID(integration_id))
            row.status, row.consecutive_failures, row.last_error_code = "error", 5, "PROVIDER_ERROR"
            await db.commit()

        harness.webhooks.result = SendResult("permanent", 404, "WEBHOOK_NOT_FOUND")
        failed = await client.post(f"{base}/{integration_id}/test", headers=headers)
        assert failed.status_code == 200, failed.text
        assert failed.json()["data"]["ok"] is False
        assert failed.json()["data"]["error"]["code"] == "WEBHOOK_NOT_FOUND"
        assert failed.json()["data"]["error"]["message"]

        harness.webhooks.result = SendResult("sent", 200)
        passed = await client.post(f"{base}/{integration_id}/test", headers=headers)
        assert passed.json()["data"] == {"ok": True, "error": None}

        [_, (provider, url, payload)] = harness.webhooks.sent
        assert (provider, url) == ("slack", SLACK)
        assert "Study A" in payload["text"]
        assert "&lt;!channel&gt;" in json.dumps(payload["attachments"])
        async with harness.factory() as db:
            row = await db.get(ProjectIntegration, UUID(integration_id))
            # A passing test does not turn an integration in error back on.
            assert (row.status, row.consecutive_failures, row.last_error_code) == (
                "error",
                5,
                "PROVIDER_ERROR",
            )
        assert code(await client.post(f"{base}/{MISSING}/test", headers=headers)) == (
            404,
            "INTEGRATION_NOT_FOUND",
        )
