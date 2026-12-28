"""The chain of handoffs, read back by the Workspace that takes the study on."""

from uuid import UUID

from management.workspace import objects, phases, settled
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import make_object, study, workspace


async def _answered(harness, workspace_id, answer):
    async with study_writes(harness.app.state, UUID(workspace_id)) as db:
        await append_record(
            db, UUID(workspace_id), kind="ask.resolved", actor_kind="agent", actor_user_id=None,
            payload={"question": f"About {answer}?", "answer": answer},
        )  # fmt: skip


async def test_design_reads_what_data_settled_up_to_the_handoff_and_nothing_later(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        user = UUID(s.session["user"]["id"])
        data = await workspace(client, s)
        question = await workspace(client, s, kind="question", name="Q")
        design = await workspace(client, s, kind="design", name="De")

        async def pin(target, made):
            async with study_writes(harness.app.state, UUID(target["id"])) as db:
                await objects.pin_input(
                    db, await db.get(Workspace, UUID(target["id"])), actor_user_id=user,
                    object_id=made["id"], version=1,
                )  # fmt: skip

        await _answered(harness, data["id"], "two shops")
        await pin(question, await make_object(harness, data["id"], "data.handoff"))
        await _answered(harness, data["id"], "said after the handoff")
        await _answered(harness, question["id"], "250 dollars")
        handed = await make_object(harness, question["id"], "question.handed")
        await pin(design, handed)

        # handed on again: the older question stays pinned, and only the later counts
        await _answered(harness, question["id"], "300 dollars")
        handed = await make_object(harness, question["id"], "question.handed")
        await pin(design, handed)

        async with study_reads(harness.app.state) as db:
            note = await settled.note(db, await db.get(Workspace, UUID(design["id"])))
            words = await settled.person_said(db, await db.get(Workspace, UUID(design["id"])))
            alone = await settled.note(db, await db.get(Workspace, UUID(data["id"])))
            source = await db.get(Workspace, UUID(question["id"]))
            shown = await settled.handed_on(db, source, [{"object_id": handed["id"], "version": 1}])
        # whoever reviews the link reads the same lines
        assert [(w["kind"], len(w["lines"])) for w in shown] == [("data", 1), ("question", 2)]
        assert note.index("two shops") < note.index("250 dollars")  # the first of the chain first
        assert "300 dollars" in note
        assert "said after the handoff" not in note and alone == ""
        # the package gets their words themselves, each with the record that holds it
        assert [(x["workspace"], x["text"]) for x in words] == [
            ("data", "two shops"), ("question", "250 dollars"), ("question", "300 dollars"),
        ]  # fmt: skip
        assert all(x["record"] and x["question"].startswith("About") for x in words)

        # and the assistant has it before each call
        read = phases.reader(harness.app.state, UUID(design["id"]), Actor("agent", user, "a:m"))
        assert "two shops" in (await read()).text
