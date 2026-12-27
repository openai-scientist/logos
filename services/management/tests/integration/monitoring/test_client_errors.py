"""Errors of the web app reach the monitoring, a few a minute from each person."""

from management.core import telemetry
from management.monitoring.router import client_errors
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers

URL = "/api/v1/client-errors"


async def test_a_screen_error_is_recorded_and_a_flood_is_not(harness: Harness, monkeypatch):
    seen = []
    monkeypatch.setattr(client_errors, "emit", lambda kind, **fields: seen.append((kind, fields)))
    body = {"error_class": "TypeError", "page": "/projects/[id]/report"}
    async with harness.client() as client:
        assert (await client.post(URL, json=body)).status_code in (401, 403)
        session = await login(harness, client, uid="a", email="a@example.com")
        headers = mutation_headers(session["csrf_token"])
        for _ in range(client_errors.LIMIT + 3):
            assert (await client.post(URL, json=body, headers=headers)).status_code == 202
        # a message is refused, so nothing a person typed can arrive in one
        extra = await client.post(URL, json={**body, "message": "x"}, headers=headers)
        assert extra.status_code == 422
    assert len(seen) == client_errors.LIMIT
    kind, fields = seen[0]
    assert kind == "web.error"
    assert set(fields["attributes"]) == set(telemetry.CATALOGUE["web.error"].attributes)
