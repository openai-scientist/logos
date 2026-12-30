"""A write decided on a state of the record that moved on is refused."""

from uuid import UUID

import pytest
from logos_question.objects import Decision

from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.record import Actor, RecordMoved, study_reads, study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import records, study, workspace


async def test_a_write_decided_on_an_older_state_is_refused(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Questions")
    app, ws_id = harness.app.state, UUID(ws["id"])
    async with study_reads(app, ws_id) as db:
        row = await db.get(Workspace, ws_id)
        first, second = await store.load(db, row), await store.load(db, row)
    first.append(Decision(stop="goal", subject="study", choice="decide a fund", by="person:a"))
    second.append(Decision(stop="goal", subject="study", choice="learn", by="person:b"))
    person = Actor("user", None)
    async with study_writes(app, ws_id) as db:
        await store.flush(db, row, first, person)
    with pytest.raises(RecordMoved):  # both read the same state; the second decided on it too
        async with study_writes(app, ws_id) as db:
            await store.flush(db, row, second, person)
    choices = [r.payload["data"]["choice"] for r in await records(harness, ws["id"])
               if r.object_kind == "question.decision"]  # fmt: skip
    assert choices == ["decide a fund"]
