"""What a project shows of its stages' work: the status an open Run gives it, the steps the
activity feed lists, and the designs that wait for a Project Manager."""

import asyncio
from uuid import UUID, uuid4

from management.notifications.service import notify_project_members
from management.workspace import runs
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_writes
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, add_member
from tests.integration.workspace.helpers import study, workspace

DESIGN = "design.protocol"


async def _start(harness: Harness, workspace_id: UUID, user_id: UUID, title: str) -> str:
    async with study_writes(harness.app.state, workspace_id) as db:
        run = await runs.start_run(
            db, harness.app.state, await db.get(Workspace, workspace_id),
            actor_user_id=user_id, title=title,
        )  # fmt: skip
        return run.id


async def _finish(harness: Harness, workspace_id: UUID, user_id: UUID, run_id: str) -> None:
    async with study_writes(harness.app.state, workspace_id) as db:
        await runs.finish_run(
            db, await db.get(Workspace, workspace_id), run_id,
            status="stopped", reason="Enough", actor_user_id=user_id,
        )  # fmt: skip


async def _step(harness, workspace_id, run_id, design_id, version, status, by, **payload) -> None:
    async with study_writes(harness.app.state, workspace_id) as db:
        row = await append_record(
            db, workspace_id, kind=f"object.{status}", payload=payload, actor_kind="user",
            actor_user_id=by, object_id=design_id, object_kind=DESIGN, version=version,
            status=status,
        )  # fmt: skip
        row.run_id = run_id


async def test_an_open_stage_run_makes_the_project_researching(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        me = UUID(s.session["user"]["id"])
        url = f"{PROJECTS}/{s.project['id']}"

        async def status() -> str:
            return (await client.get(url)).json()["data"]["status"]

        before = await status()
        explore = UUID((await workspace(client, s, kind="explore", name="Mine"))["id"])
        await _start(harness, explore, me, "Reading")
        assert await status() == before  # one member's own reading is not the project's research

        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        first = await _start(harness, design, me, "One")
        second = await _start(harness, design, me, "Two")
        assert await status() == "researching"
        await _finish(harness, design, me, first)
        assert await status() == "researching"  # the other one is still open
        await _finish(harness, design, me, second)
        assert await status() == before


async def test_the_feed_lists_the_steps_of_the_stages_among_the_audit_events(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        me = UUID(s.session["user"]["id"])
        url = f"{PROJECTS}/{s.project['id']}/activity"
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        run_id, design_id = await _start(harness, design, me, "Study hours"), str(uuid4())
        steps = [(1, "draft", {"data": {"title": "Hours help", "protocol": "SECRET-PLAN"}}),
                 (2, "proposed", {}), (2, "rejected", {"reason": "Why"}), (3, "proposed", {}),
                 (3, "approved", {}), (4, "committed", {}), (3, "superseded", {})]  # fmt: skip
        for version, status, payload in steps:
            await _step(harness, design, run_id, design_id, version, status, me, **payload)
        await _finish(harness, design, me, run_id)

        response = await client.get(url, params={"category": "research"})
        assert response.status_code == 200, response.text
        items = response.json()["data"]
        assert [item["action"] for item in items] == [
            "stage_run.stopped", "design.locked", "design.submitted", "design.returned",
            "design.submitted", "design.created", "stage_run.started",
        ]  # fmt: skip
        assert items[0]["resource"]["display_name"] == "Design run #001 · Study hours"
        assert items[1]["resource"] == {
            "type": "design", "id": design_id, "stage": "design", "workspace_id": str(design),
            "run_id": run_id, "display_name": "Hours help", "available": True,
        }  # fmt: skip
        assert "SECRET-PLAN" not in response.text and "payload" not in items[1]

        everything = (await client.get(url)).json()
        assert everything["meta"]["pagination"]["total"] == len(everything["data"]) > len(items)
        times = [item["created_at"] for item in everything["data"]]
        assert times == sorted(times, reverse=True)
        page = (await client.get(url, params={"limit": 2, "offset": 1})).json()["data"]
        assert [i["id"] for i in page] == [i["id"] for i in everything["data"][1:3]]
        one = (await client.get(url, params={"action": "design.returned"})).json()["data"]
        assert [item["action"] for item in one] == ["design.returned"]
        assert (await client.get(url, params={"category": "members"})).json()["data"][0][
            "category"
        ] == "members"
        nobody = await client.get(url, params={"category": "research", "actor": str(uuid4())})
        assert nobody.json()["data"] == []
        known = (await client.get(f"{url}/actions")).json()["data"]
        assert {"stage_run.stopped", "handoff.approved", "design.locked"} <= {
            entry["action"] for entry in known
        }


async def test_submitted_designs_are_listed_across_runs_for_who_can_approve(harness: Harness):
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        me = UUID(s.session["user"]["id"])
        member = await login(harness, other, uid="member", email="member@example.com")
        await add_member(client, s.session, s.project["id"], "member@example.com", "researcher")
        theirs = UUID(member["user"]["id"])
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        url = f"{s.base}/{design}/design/reviews"
        one = await _start(harness, design, theirs, "One")
        two = await _start(harness, design, theirs, "Two")

        def made(title: str, by: UUID) -> dict:
            return {"data": {"title": title, "created_by": str(by)}}

        await _step(harness, design, one, "waiting", 1, "draft", theirs, **made("Waiting", theirs))
        await _step(harness, design, one, "waiting", 2, "proposed", theirs)
        await _step(harness, design, one, "draft", 1, "draft", theirs, **made("Draft", theirs))
        await _step(harness, design, two, "sent-back", 1, "draft", theirs, **made("Back", theirs))
        await _step(harness, design, two, "sent-back", 2, "proposed", theirs)
        await _step(harness, design, two, "sent-back", 2, "rejected", me)
        await _step(harness, design, two, "own", 1, "draft", me, **made("Own", me))
        await _step(harness, design, two, "own", 2, "proposed", me)

        async def seen(who) -> dict:
            response = await who.get(url)  # two Runs are open: no Run needs to be named
            assert response.status_code == 200, response.text
            return {item["id"]: item for item in response.json()["data"]}

        mine = await seen(client)
        assert set(mine) == {"waiting", "sent-back", "own"}  # a draft waits for nobody
        assert mine["waiting"]["can_approve"] and mine["waiting"]["run_number"] == 1
        assert mine["own"]["can_approve"]  # the only Project Manager
        assert mine["sent-back"]["status"] == "rejected"
        assert not mine["sent-back"]["can_approve"]
        assert mine["sent-back"]["submitted_by"] == str(theirs)
        assert mine["sent-back"]["decided_by"] == str(me)
        assert not any(item["can_approve"] for item in (await seen(other)).values())

        await _finish(harness, design, theirs, one)
        closed = (await seen(client))["waiting"]
        assert not closed["open"] and not closed["can_approve"]


async def test_a_notice_written_with_a_record_reaches_the_live_stream(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        me, project = UUID(s.session["user"]["id"]), UUID(s.project["id"])
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        async with harness.app.state.notification_hub.subscribe(me) as signals:
            async with study_writes(harness.app.state, design) as db:
                await notify_project_members(db, project, "design_submitted", note="Hours help")
                await db.flush()
                assert signals.empty()  # nothing is told before the commit
            await asyncio.wait_for(signals.get(), 2)
