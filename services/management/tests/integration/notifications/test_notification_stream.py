import pytest

from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import open_stream


@pytest.mark.asyncio
async def test_an_open_stream_ends_when_its_session_is_revoked(harness: Harness, monkeypatch):
    # The harness has one SQLite connection: a keep-alive that closes its session in the middle
    # of the sign-out would roll the sign-out back, so the stream is quiet until that is done.
    monkeypatch.setattr("management.notifications.router.KEEP_ALIVE_SECONDS", 1)
    async with harness.client() as client:
        member = await login(harness, client, uid="member", email="member@example.com")
        async with open_stream(harness, client) as (_, stream):
            await stream.snapshot()
            out = await client.post(
                "/api/v1/auth/logout", headers=mutation_headers(member["csrf_token"])
            )
            assert out.status_code == 200
            frame = await stream.frame()
            assert frame.startswith("event: session-ended"), frame
