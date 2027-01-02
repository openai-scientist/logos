"""What a project shows of its stages' work: the status an open Run gives it, the steps the
activity feed lists, and the designs that wait for a Project Manager."""

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from management.core.errors import APIError
from management.notifications.service import notify_project_members
from management.workspace import attention, runs
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import append_record, study_writes
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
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
            harness.app.state, db, await db.get(Workspace, workspace_id), run_id,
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


async def _job(harness: Harness, workspace_id: UUID, run_id: str, kind: str, **payload) -> None:
    async with study_writes(harness.app.state, workspace_id) as db:
        row = await append_record(
            db,
            workspace_id,
            kind=kind,
            payload=payload,
            actor_kind="platform",
            actor_user_id=None,
        )
        row.run_id = run_id


async def _refresh(harness: Harness, workspace_id: UUID) -> None:
    async with study_writes(harness.app.state, workspace_id) as db:
        await runs.refresh_status(db, await db.get(Workspace, workspace_id))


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


async def test_the_inbox_lists_what_waits_for_each_member(harness: Harness):
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        me = UUID(s.session["user"]["id"])
        member = await login(harness, other, uid="member", email="member@example.com")
        await add_member(client, s.session, s.project["id"], "member@example.com", "researcher")
        theirs = UUID(member["user"]["id"])
        data = UUID((await workspace(client, s, kind="data", name="Data"))["id"])
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        execution = UUID((await workspace(client, s, kind="execution", name="Execution"))["id"])

        async def waits(who) -> list[tuple[str, str, str]]:
            response = await who.get("/api/v1/inbox/platform")
            assert response.status_code == 200, response.text
            return sorted((i["kind"], i["data"]["step"], i["title"])
                          for i in response.json()["data"])  # fmt: skip

        async def status() -> str:
            shown = await client.get(f"{PROJECTS}/{s.project['id']}")
            return shown.json()["data"]["status"]

        prepared = await _start(harness, data, theirs, "Clean the survey")
        tested = await _start(harness, execution, theirs, "Test it")
        drawn = await _start(harness, design, theirs, "Plan it")
        waiting = [("stage_run", "continue", "Data preparation run #001"),
                   ("stage_run", "continue", "Execution run #001")]  # fmt: skip
        assert await waits(other) == waiting
        assert await waits(client) == []  # another member's Run waits for them

        # a turn of the agent, then an experiment: the Runs do not wait while something works
        async with harness.app.state.session_factory() as db:
            turn = AgentSession(workspace_id=data, role="assistant", run_id=prepared,
                                status="running", created_by=theirs)  # fmt: skip
            db.add(turn)
            await db.commit()
        soon = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
        job = {"job_id": "one", "deadline": soon}
        await _job(harness, execution, tested, "execution.run_started", **job)
        assert await waits(other) == []
        async with harness.app.state.session_factory() as db:
            (await db.get(AgentSession, turn.id)).status = "waiting_approval"
            await db.commit()
        await _job(harness, execution, tested, "execution.run_done", **job)
        assert await waits(other) == waiting

        # the opening of the sealed rows waits for a person while the assistant still writes
        async with harness.app.state.session_factory() as db:
            writing = AgentSession(workspace_id=execution, role="assistant", run_id=tested,
                                   status="running", created_by=theirs)  # fmt: skip
            db.add(writing)
            await db.commit()
        assert await waits(other) == waiting[:1]
        built = {"job_id": "two", "design": "d", "part": "development"}
        await _job(harness, execution, tested, "execution.run_started", **built, deadline=soon)
        assert await waits(other) == waiting[:1]
        await _job(harness, execution, tested, "execution.run_done", **built, result={})
        assert await waits(other) == waiting
        await _job(harness, execution, tested, "execution.seal_opened", reason="The plan is final")
        assert await waits(other) == waiting[:1]
        async with harness.app.state.session_factory() as db:
            (await db.get(AgentSession, writing.id)).status = "idle"
            await db.commit()
        assert await waits(other) == waiting

        made = {"data": {"title": "Hours", "created_by": str(theirs)}}
        await _step(harness, design, drawn, "d", 1, "draft", theirs, **made)
        assert await waits(client) == [] and await status() == "researching"
        await _step(harness, design, drawn, "d", 2, "proposed", theirs)
        assert await waits(client) == [("design", "decide", "Hours")]
        assert await waits(other) == waiting
        await _refresh(harness, design)
        assert await status() == "needs_review"
        await _step(harness, design, drawn, "d", 2, "rejected", me, reason="Why")
        assert await waits(client) == []
        assert await waits(other) == [("design", "revise", "Hours"), *waiting]
        await _refresh(harness, design)
        assert await status() == "researching"

        # locked, the plan waits for who sent it to hand it off, with the others of its Run
        await _step(harness, design, drawn, "d", 3, "proposed", theirs)
        await _step(harness, design, drawn, "d", 4, "committed", me)
        assert await waits(client) == []
        assert await waits(other) == [("design", "hand_on", "Hours"), *waiting]
        second = {"data": {"title": "Sleep", "created_by": str(theirs)}}
        await _step(harness, design, drawn, "e", 1, "draft", theirs, **second)
        assert await waits(other) == [("design", "hand_on", "Hours"), *waiting]
        await _step(harness, design, drawn, "e", 2, "proposed", theirs)
        assert await waits(other) == waiting
        await _step(harness, design, drawn, "e", 3, "committed", me)
        assert [w[:2] for w in await waits(other)][:1] == [("design", "hand_on")]
        assert len(await waits(other)) == len(waiting) + 1
        await _finish(harness, design, theirs, drawn)
        assert await waits(other) == waiting  # a finished Run takes no change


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


async def test_every_member_s_pages_follow_a_step_without_a_notice(harness: Harness):
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        member = await login(harness, other, uid="member", email="member@example.com")
        await add_member(client, s.session, s.project["id"], "member@example.com", "researcher")
        me, theirs = UUID(s.session["user"]["id"]), UUID(member["user"]["id"])
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        before = (await client.get("/api/v1/notifications")).json()["data"]
        hub = harness.app.state.notification_hub
        async with hub.subscribe(me) as mine, hub.subscribe(theirs) as page:
            await _start(harness, design, theirs, "Plan it")
            for signals in (mine, page):
                await asyncio.wait_for(signals.get(), 2)
                assert hub.take_projects(signals) == {UUID(s.project["id"])}
                assert hub.take_projects(signals) == set()  # told once
        assert (await client.get("/api/v1/notifications")).json()["data"] == before


async def test_the_managers_hear_that_a_study_was_run_to_its_conclusion(harness: Harness):
    async with harness.client() as client, harness.client() as researcher_client:
        s = await study(harness, client)
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        await add_member(client, s.session, s.project["id"], "researcher@example.com", "researcher")
        me, them = UUID(s.session["user"]["id"]), UUID(researcher["user"]["id"])

        async def finish(kind: str, by: UUID, status: str) -> tuple[UUID, str]:
            place = UUID((await workspace(client, s, kind=kind, name=kind))["id"])
            run_id = await _start(harness, place, by, f"{kind} {status}")
            async with study_writes(harness.app.state, place) as db:
                await runs.finish_run(
                    harness.app.state, db, await db.get(Workspace, place), run_id,
                    status=status, reason="Done", actor_user_id=by,
                )  # fmt: skip
            return place, run_id

        async def told() -> list[dict]:
            items = (await client.get("/api/v1/notifications")).json()["data"]
            return [item for item in items if item["kind"] == "study_finished"]

        await finish("design", them, "completed")  # not the last stage
        await finish("execution", them, "stopped")
        await finish("execution", me, "completed")  # the manager's own doing
        assert await told() == []

        place, run_id = await finish("execution", them, "completed")
        (notice,) = await told()
        assert notice["note"] == "execution completed"
        assert (notice["workspace_id"], notice["subject_id"]) == (str(place), run_id)
        assert notice["actor_user_id"] == str(them)
        others = (await researcher_client.get("/api/v1/notifications")).json()["data"]
        assert "study_finished" not in [item["kind"] for item in others]


async def _member(harness: Harness, client, other, s, name: str) -> UUID:
    session = await login(harness, other, uid=name, email=f"{name}@example.com")
    await add_member(client, s.session, s.project["id"], f"{name}@example.com", "researcher")
    other.headers.update(mutation_headers(session["csrf_token"]))
    return UUID(session["user"]["id"])


async def _told(client, kind: str) -> list[dict]:
    items = (await client.get("/api/v1/notifications")).json()["data"]
    return [item for item in items if item["kind"] == kind]


async def test_a_question_given_to_a_member_reaches_them_until_a_design_is_submitted(
    harness: Harness,
):
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        me, theirs = UUID(s.session["user"]["id"]), await _member(harness, client, other, s, "ana")
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        run_id = await _start(harness, design, me, "Plan it")
        question = {"object_id": "q", "version": 1, "text": "Do hours help?"}
        made = {"data": {"title": "Hours", "created_by": str(me), "question": question}}
        await _step(harness, design, run_id, "d", 1, "draft", me, **made)

        url = f"{s.base}/{design}/design/assignments"
        body = {"question_key": "q:1", "assignee_user_id": str(theirs), "due": "2027-01-05"}
        assert (await client.post(url, json=body, headers=s.headers)).status_code == 201
        (notice,) = await _told(other, "design_assigned")
        assert (notice["note"], notice["subject_id"]) == ("Do hours help?", "d")

        async def waits() -> list[tuple[str, str]]:
            items = (await other.get("/api/v1/inbox/platform")).json()["data"]
            return [(i["title"], i["summary"]) for i in items]

        async def shown() -> dict:
            return (await client.get(url)).json()["data"][0]

        assert await waits() == [("Do hours help?", "Assigned to you, due 2027-01-05")]
        assert (await shown())["open"] is True and (await shown())["design_id"] == "d"
        await _step(harness, design, run_id, "d", 2, "proposed", theirs)
        assert await waits() == [] and (await shown())["open"] is False


async def test_who_started_a_run_hears_that_it_waits_and_that_another_ended_it(harness: Harness):
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        me, theirs = UUID(s.session["user"]["id"]), await _member(harness, client, other, s, "ana")
        data = UUID((await workspace(client, s, kind="data", name="Data"))["id"])
        run_id = await _start(harness, data, theirs, "Clean the survey")

        async def notes() -> list[str]:
            return [n["note"] for n in await _told(other, "run_awaiting_review")]

        async with harness.app.state.session_factory() as db:
            turn = AgentSession(workspace_id=data, role="assistant", run_id=run_id,
                                status="running", created_by=theirs)  # fmt: skip
            db.add(turn)
            await db.commit()
        await attention.tell(harness.app.state, data, run_id)
        assert await notes() == []  # the agent works

        for status, note in (("idle", "paused"), ("waiting_approval", "asks")):
            async with harness.app.state.session_factory() as db:
                (await db.get(AgentSession, turn.id)).status = status
                await db.commit()
            async with harness.app.state.notification_hub.subscribe(theirs) as page:
                await attention.tell(harness.app.state, data, run_id)
                await asyncio.wait_for(page.get(), 5)  # their open pages hear it at once
            assert await notes() == [f"{note}: Clean the survey"]  # one notice, the latest
            read = await other.post("/api/v1/notifications/read-all")
            assert read.status_code < 300, read.text  # one of a Run they saw is replaced too
        assert await _told(client, "run_awaiting_review") == []

        async def ended(status: str, **more) -> None:
            await _job(
                harness, data, run_id, "turn.finished", role="assistant", status=status, **more
            )
            async with harness.app.state.session_factory() as db:
                (await db.get(AgentSession, turn.id)).status = "idle"
                await db.commit()
            await attention.tell(harness.app.state, data, run_id)

        await ended("interrupted", resume_at="2027-01-01T00:00:00+00:00")
        assert await notes() == ["asks: Clean the survey"]  # it goes on by itself
        await ended("interrupted")
        assert await notes() == ["failed: Clean the survey"]

        await _finish(harness, data, me, run_id)
        assert await notes() == []
        (notice,) = await _told(other, "run_finished")
        assert notice["note"] == "stopped: Clean the survey"
        assert notice["actor_user_id"] == str(me)


async def test_only_who_started_a_run_and_the_managers_decide_in_it(harness: Harness):
    async with harness.client() as client, harness.client() as one, harness.client() as two:
        s = await study(harness, client)
        ana = await _member(harness, client, one, s, "ana")
        await _member(harness, client, two, s, "bo")
        place = (await workspace(client, s, kind="data", name="Data"))["id"]
        url = f"{s.base}/{place}"

        async def opens(who) -> int:
            run_id = await _start(harness, UUID(place), ana, "Clean the survey")
            headers = s.headers if who is client else {}
            made = await who.post(
                f"{url}/sessions", params={"run_id": run_id}, json={"role": "assistant"},
                headers=headers,
            )  # fmt: skip
            end = await who.post(
                f"{url}/runs/{run_id}/finish", json={"status": "stopped"}, headers=headers
            )
            assert (made.status_code == 403) == ("RUN_NOT_YOURS" in end.text), end.text
            read = await who.get(f"{url}/sessions", params={"run_id": run_id})
            assert read.status_code == 200, read.text
            return made.status_code

        assert await opens(two) == 403
        assert await opens(one) == 201 and await opens(client) == 201


async def test_a_completed_project_starts_no_run_and_still_lists_what_is_open(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        me = UUID(s.session["user"]["id"])
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        data = UUID((await workspace(client, s, kind="data", name="Data"))["id"])
        await _start(harness, data, me, "Clean the survey")
        url = f"{PROJECTS}/{s.project['id']}"
        assert (await client.post(f"{url}/complete", headers=s.headers)).status_code == 200
        with pytest.raises(APIError, match="completed"):
            await _start(harness, design, me, "Plan it")
        items = (await client.get("/api/v1/inbox/platform")).json()["data"]
        assert [i["title"] for i in items] == ["Data preparation run #001"]
        assert (await client.post(f"{url}/reopen", headers=s.headers)).status_code == 200
        await _start(harness, design, me, "Plan it")
