"""The research record is event-sourced: a write decided on a state that moved on is refused,
and every event names the request it came from."""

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


async def test_every_event_of_a_request_names_the_request(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Questions")
        answer = await client.post(
            f"{s.base}/{ws['id']}/question/decisions",
            json={"stop": "goal", "subject": "study", "choice": "learn"},
            headers=s.headers,
        )
        assert answer.status_code == 201, answer.text
    request_id = answer.json()["meta"]["request_id"]
    mine = [r for r in await records(harness, ws["id"]) if r.object_kind == "question.decision"]
    assert mine and all(r.correlation_id == request_id for r in mine)
    assert all(r.schema_version == 1 for r in mine)
