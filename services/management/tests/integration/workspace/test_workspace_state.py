"""The kept record of a data Workspace: equal to one read from the start, grown by what another
process writes, and unchanged by an operation that failed."""

from uuid import UUID

import pytest
from logos_data.objects import Limitation
from logos_data.record import _line

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.data.store import projections_of
from management.workspace.record import CORE, Actor, append_record, object_id, study_writes
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    add_step,
    approve_step,
    intake_of,
    open_data,
    phases_url,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table


async def _checked(harness, client, s) -> tuple[dict, str]:
    """A data Workspace whose dataset version went through the checks: it and its data base."""
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    version_id = await intake_of(client, s, uploaded.json()["data"])
    await open_data(client, s, ws, version_id, outcome="y")
    await _job(
        harness,
        client,
        base,
        await client.post(
            f"{base}/checks",
            json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
            headers=s.headers,
        ),
    )
    return ws, base


def _actor(s) -> Actor:
    return Actor("user", UUID(s.session["user"]["id"]), "test")


async def _scenario(harness, client, s) -> tuple[dict, str]:
    """A step proposed and approved, the content sealed, the next phase entered."""
    ws, base = await _checked(harness, client, s)
    proposed = await add_step(
        harness, client, s, ws,
        kind="to_missing", columns=["pdays"],
        params={"values": [999], "reason": "not_applicable"},
        reason="999 is no number of days",
    )  # fmt: skip
    assert proposed.status_code == 201, proposed.text
    step_id = proposed.json()["data"]["steps"][-1]["id"]
    approved = await approve_step(harness, client, s, ws, step_id, reason="right")
    assert approved.status_code in (200, 201), approved.text
    jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])
    await jobs.run(
        harness.app.state, workspace_id, lambda r: service.seal(r, "random", 0.2, []), _actor(s)
    )
    rows = (await client.get(phases_url(base))).json()["data"]["phases"]
    (now,) = [p for p in rows if p["current"]]
    to = rows[now["phase"] + 1]["key"]
    moved = await client.post(
        phases_url(base), json={"to": to, "summary": "the data are chosen"}, headers=s.headers
    )
    assert moved.status_code == 201, moved.text
    return ws, base


def _state(r) -> dict:
    return {
        "progress": service.progress(r),
        "phases": service.phase_rows(r),
        "handoff": service.handoff(r),
    }


async def test_the_kept_record_gives_what_a_record_read_from_the_start_gives(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _scenario(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])
        projections = projections_of(harness.app.state)
        built = projections.built
        kept = await jobs.run(harness.app.state, workspace_id, _state, _actor(s))
        assert projections.built == built  # the kept record answered
        projections.drop(workspace_id)
        fresh = await jobs.run(harness.app.state, workspace_id, _state, _actor(s))
        assert projections.built == built + 1  # read from the start
    assert kept["progress"]["clean_version"] is not None
    assert kept == fresh


async def test_a_record_written_elsewhere_shows_at_the_next_call(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _checked(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])

        def texts(r) -> list[str]:
            return [x.text for x in service.cleaning(r).limitations()]

        assert "written by another process" not in await jobs.run(
            harness.app.state, workspace_id, texts, _actor(s)
        )
        version = await jobs.run(
            harness.app.state, workspace_id, lambda r: service.cleaning(r).version.id, _actor(s)
        )
        projections = projections_of(harness.app.state)
        built, applied = projections.built, projections.applied
        # as another process would: a core line written to the Study Record, past the kept one
        item = Limitation(kind="elsewhere", text="written by another process", based_on=[version])
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db,
                workspace_id,
                kind="object.committed",
                payload={"summary": "Limitation.", CORE: _line(item)},
                object_id=object_id(item.id, workspace_id),
                object_kind="data.limitation",
                version=1,
                status="committed",
                actor_kind="user",
                actor_user_id=None,
            )
        seen = await jobs.run(harness.app.state, workspace_id, texts, _actor(s))
    assert "written by another process" in seen
    # the kept record grew by that one line; nothing was read again from the start
    assert (projections.built, projections.applied) == (built, applied + 1)


async def test_a_failed_operation_leaves_the_kept_record_as_the_study_record_holds_it(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _checked(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])

        def append_then_fail(r):
            service.cleaning(r).add_limitation("never", "never written")
            raise service.CleaningError("refused after appending")

        with pytest.raises(service.CleaningError):
            await jobs.run(harness.app.state, workspace_id, append_then_fail, _actor(s))
        seen = await jobs.run(
            harness.app.state,
            workspace_id,
            lambda r: [x.text for x in service.cleaning(r).limitations()],
            _actor(s),
        )
    assert "never written" not in seen
