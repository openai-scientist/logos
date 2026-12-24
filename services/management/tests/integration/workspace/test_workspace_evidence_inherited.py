"""What a Workspace rests on carries its limits along: a claim the data Workspace lowered on
everything before the pin lowers the question Workspace's claim and shows among its limitations,
naming where it comes from; what the data Workspace records after the pin is not inherited."""

from uuid import UUID

from management.workspace import evidence
from management.workspace.models import WorkspaceInput
from management.workspace.record import append_record
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace

COMMON = {"actor_kind": "agent", "actor_user_id": None}
#: a handoff record with no core line: the question stage reads none of it, only the pin
HANDOFF = {"summary": "the data handed on"}


async def _lower(db, workspace_id: UUID, summary: str, scope=None) -> None:
    await append_record(
        db,
        workspace_id,
        kind="claim.lowered",
        payload={"summary": summary, "scope": scope or []},
        **COMMON,
    )


async def test_a_claim_the_data_lowered_before_the_pin_lowers_the_question(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s, kind="data", name="data")
        ws = await workspace(client, s, kind="question", name="Questions")
        data_id, question_id = UUID(data["id"]), UUID(ws["id"])
        async with harness.factory() as db:
            await _lower(db, data_id, "the outcome was left to the system")
            await _lower(db, data_id, "age is coarse", scope=["age"])
            await append_record(
                db, data_id, kind="object.created", payload=HANDOFF,
                object_id="handoff-1", object_kind="data.handoff", version=1, **COMMON,
            )  # fmt: skip
            await _lower(db, data_id, "said after the pin")
            await db.commit()
            assert await evidence.lowered(db, question_id) is False  # nothing pinned yet
            db.add(WorkspaceInput(workspace_id=question_id, object_id="handoff-1", version=1,
                                  source_workspace_id=data_id))  # fmt: skip
            await db.commit()
            assert await evidence.lowered(db, question_id) is True
        got = await client.get(f"{s.base}/{ws['id']}/question/evidence")
    assert got.status_code == 200, got.text
    inherited = [x for x in got.json()["data"]["limitations"] if x.get("from")]
    assert [x["text"] for x in inherited] == ["the outcome was left to the system", "age is coarse"]
    assert inherited[0]["from"]["kind"] == "data" and inherited[1]["scope"] == ["age"]


async def test_a_lowering_with_a_scope_does_not_lower_the_whole_question(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s, kind="data", name="data")
        ws = await workspace(client, s, kind="question", name="Questions")
    data_id, question_id = UUID(data["id"]), UUID(ws["id"])
    async with harness.factory() as db:
        await _lower(db, data_id, "age is coarse", scope=["age"])
        await append_record(
            db, data_id, kind="object.created", payload=HANDOFF,
            object_id="handoff-2", object_kind="data.handoff", version=1, **COMMON,
        )  # fmt: skip
        db.add(WorkspaceInput(workspace_id=question_id, object_id="handoff-2", version=1,
                              source_workspace_id=data_id))  # fmt: skip
        await db.commit()
        assert await evidence.lowered(db, question_id) is False
