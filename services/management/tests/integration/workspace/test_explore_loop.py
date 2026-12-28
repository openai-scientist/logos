"""A data issue found in Explore goes back to the data Workspace with its measured evidence."""

from __future__ import annotations

from uuid import UUID

import pytest

from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    intake_of,
    open_data,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_explore_workspace import (  # noqa: F401 - the fixture
    CODE,
    DIALOG,
    LocalSandbox,
    _ask,
    _explorer,
    _meanings,
    _pin,
    agent_env,
    clinic_csv,
)
from tests.integration.workspace.test_workspace_data import _job

pytestmark = pytest.mark.usefixtures("agent_env")

EXPLORER = "http://explorer.test"
AGENT = Actor("agent", None, "assistant:test")
#: Rows whose wait is the code -1, published as text: every tenth row from the fourth.
CODED = 30


async def _setup(harness: Harness, client):
    """A data Workspace that published the clinic data, and an Explore Workspace pinning it."""
    s = await study(harness, client)

    async def build():
        data = await workspace(client, s)
        base = f"{s.base}/{data['id']}/data"
        up = await upload_dataset(
            client, s.session, s.project["id"], content=clinic_csv(), filename="clinic.csv"
        )
        assert up.status_code == 201, up.text
        version_id = await intake_of(client, s, up.json()["data"])
        await open_data(client, s, data, version_id, outcome="no_show", purpose="explore")
        checks = await client.post(
            f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
        )
        await _job(harness, client, base, checks)
        await jobs_of(harness.app.state).run(harness.app.state, UUID(data["id"]), _meanings, AGENT)
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        (handoff,) = [
            r for r in await records(harness, data["id"]) if r.object_kind == "data.handoff"
        ]
        explore = await workspace(client, s, kind="explore", name="Explore")
        pinned = await _pin(client, s, explore, handoff.object_id)
        return data, explore, pinned, published.json()["data"]

    data, explore, pinned, version = await harness.remembered(client, ("published_explore",), build)
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    harness.app.state.settings.explorer_url = EXPLORER
    return s, data, explore, pinned, version


def _blanked_index(cell: dict) -> int:
    return next(i for i, e in enumerate(cell["effects"]["effects"]) if e["kind"] == "rows_dropped")


async def _report(client, s, ws: dict, cell: dict, message="-1 is not a wait"):
    return await client.post(
        f"{s.base}/{ws['id']}/explore/cells/{cell['id']}/issues",
        json={"effect_index": _blanked_index(cell), "message": message}, headers=s.headers,
    )  # fmt: skip


async def test_a_data_issue_goes_back_with_its_evidence_and_is_counted_once(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, data, explore, _, _ = await _setup(harness, client)
        _explorer(harness, sent)
        first = (await _ask(client, s, explore)).json()["data"]
        second = (await _ask(client, s, explore, question="mean wait again")).json()["data"]
        reported = await _report(client, s, explore, first)
        again = await _report(client, s, explore, second)
        listed = (await client.get(f"{s.base}/{explore['id']}/explore/issues")).json()["data"]
        to_data = [r for r in await records(harness, data["id"]) if r.object_kind == "data_issue"]
        from_explore = [r.kind for r in await records(harness, explore["id"])]

    assert reported.status_code == 201, reported.text
    issue = reported.json()["data"]
    assert issue["sent"] is True and issue["status"] == "proposed"
    evidence = issue["evidence"]
    assert evidence["column"] == "minutes_waited" and evidence["values"] == ["-1"]
    assert evidence["rows"] == CODED
    assert evidence["dataset_version_id"] == first["dataset_version_id"]
    # one request in the data Workspace, carrying the evidence and its preview
    (request,) = to_data
    body = request.payload["data"]
    assert request.status == "proposed"
    assert body["evidence"]["issue_key"] == evidence["issue_key"]
    assert body["preview"]["key"] == "data_issue.preview"
    assert "request.sent" in from_explore
    # the same column and values from another cell is counted on the open issue
    assert again.status_code == 200, again.text  # counted on the open issue
    assert again.json()["data"]["sent"] is False
    assert again.json()["data"]["seen_in"] == 2
    assert [i["seen_in"] for i in listed] == [2]
