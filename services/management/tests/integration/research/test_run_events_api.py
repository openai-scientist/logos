import pytest

from tests.helpers.harness import Harness
from tests.helpers.notifications import open_stream, team
from tests.helpers.projects import PROJECTS, remove
from tests.helpers.research import start_run


@pytest.mark.asyncio
async def test_an_open_run_stream_ends_when_the_member_is_removed(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("management.research.router.runs.KEEP_ALIVE_SECONDS", 0.2)
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
    ):
        manager, researcher, _, project, version, members = await team(
            harness, manager_client, researcher_client, reviewer_client
        )
        run = (await start_run(manager_client, manager, project["id"], version["id"])).json()[
            "data"
        ]
        path = f"{PROJECTS}/{project['id']}/runs/{run['id']}/events/stream"
        async with open_stream(harness, researcher_client, path) as (started, stream):
            assert started["status"] == 200
            assert await stream.frame() == "retry: 3000"
            removed = await remove(
                manager_client, manager, project["id"], members["researcher"]["id"]
            )
            assert removed.status_code == 200, removed.text
            # Keep-alives may come first; the stream then ends with the denial and nothing else.
            frame = await stream.frame()
            for _ in range(20):
                if not frame.startswith((": keep-alive", "event: run-event")):
                    break
                frame = await stream.frame()
            assert frame.startswith("event: session-ended"), frame
            assert '"code":"NOT_FOUND"' in frame
