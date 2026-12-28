"""The work goes on when no person says so: a turn cut off, a server started again, a request
between Workspaces, and a question chosen or handed on too early."""

import asyncio
import contextlib
import random
from types import SimpleNamespace as N
from uuid import UUID

import httpx
import openai
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Refused
from logos_agent.runtime import SETTLE_NUDGES, UNSAID
from logos_question.objects import Critique, Question, Resolution

from management.workspace import continuity, objects, runs, settled
from management.workspace import review as reviews
from management.workspace.data.jobs import jobs_of
from management.workspace.design import initiative, researcher
from management.workspace.design.researcher import pending_requests
from management.workspace.models import AgentSession, Workspace
from management.workspace.question import phase_hooks
from management.workspace.record import append_record, study_reads, study_writes
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(continuity, "DELAYS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(continuity, "LIMIT_WAIT", 0.0)


class DownFor(ScriptedModel):
    """A provider that answers 503 to the first ``times`` calls, or 429 with a time to wait."""

    def __init__(self, times, steps, limit=None):
        super().__init__(steps)
        self.times, self.asked, self.limit = times, 0, limit

    async def stream_response(self, *args, **kwargs):
        self.asked += 1
        if self.asked <= self.times:
            request = httpx.Request("POST", "http://router.test/v1/responses")
            if self.limit is not None:
                headers = {"retry-after": str(self.limit)}
                raise openai.RateLimitError(
                    "limit", response=httpx.Response(429, request=request, headers=headers),
                    body=None,
                )  # fmt: skip
            raise openai.InternalServerError(
                "down", response=httpx.Response(503, request=request), body=None
            )
        async for event in super().stream_response(*args, **kwargs):
            yield event


async def _statuses(harness, ws):
    return [
        r.payload["status"] for r in await records(harness, ws["id"]) if r.kind == "turn.finished"
    ]


async def _status(harness, session):
    async with study_reads(harness.app.state) as db:
        return (await db.get(AgentSession, UUID(session["id"]))).status


@pytest.mark.parametrize(
    ("down", "statuses"),
    [
        (2, ["interrupted"] * 2 + ["done"]),
        (5, ["interrupted"] * 5 + ["done"]),
        (99, ["interrupted"] * 13),
    ],
)
async def test_a_turn_the_provider_cut_off_goes_on_by_itself_a_few_times(harness, down, statuses):
    async with harness.client() as client:
        s = await study(harness, client)
        model = DownFor(down, [[assistant_message("back")]] * (1 + SETTLE_NUDGES))
        harness.app.state.workspace_models = lambda role: model
        ws = await workspace(client, s)
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"])
        assert await _statuses(harness, ws) == statuses
        assert await _status(harness, session) == "idle"


async def test_each_kind_of_cut_has_its_own_cap_and_any_mix_of_them_ends(monkeypatch):
    """A limit and an outage in turn went on for ever; four outages, then one restart, stopped."""
    ends: list[N] = []

    async def latest(_db, _workspace):
        return ends[: continuity.LIMIT_TRIES + len(continuity.DELAYS) + 1]

    monkeypatch.setattr(continuity, "_ends", latest)
    monkeypatch.setattr(continuity, "study_reads", lambda *_: contextlib.nullcontext())

    async def until_it_stops(cuts) -> int:
        ends.clear()
        for n, provider in enumerate(cuts, start=1):
            if await continuity.goes_on(None, None, provider) is None:
                return n
            ends.insert(0, N(payload={"status": "interrupted", "provider": provider}))
        return 0  # it still goes on

    limit, down, restart = {"status_code": 429, "wait_s": None}, {"status_code": 503}, None
    assert await until_it_stops([limit, down] * 100) == 13
    assert await until_it_stops([down] * 4 + [restart]) == 0
    assert await until_it_stops([down] * 4 + [restart] * 4) == 8
    draw = random.Random(3)
    for _ in range(300):
        cuts = [draw.choice([limit, down, restart]) for _ in range(40)]
        assert 0 < await until_it_stops(cuts) <= 16


async def test_a_question_taken_up_after_a_cut_is_not_left_with_an_empty_reply(harness):
    """The turn the platform goes on with is still the researcher's: they wait for its answer."""
    async with harness.client() as client:
        s = await study(harness, client)
        model = DownFor(1, [[assistant_message("")]] + [[assistant_message("back")]] * 9)
        harness.app.state.workspace_models = lambda role: model
        ws = await workspace(client, s)
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"], "What sells best?")
        assert await _statuses(harness, ws) == ["interrupted", "done"]
        assert UNSAID in str(model.last_call.input)


async def test_a_usage_limit_is_waited_for_and_a_restart_does_not_lose_the_wait(
    harness, monkeypatch
):
    """A limit over an hour ended the turn as failed, and nothing went on after it."""
    waits: list[float] = []
    lifted = asyncio.Event()
    sleep = asyncio.sleep

    async def wait(seconds):
        if seconds < 60:
            return await sleep(seconds)
        waits.append(seconds)
        await lifted.wait()

    monkeypatch.setattr(continuity, "asyncio", N(sleep=wait, create_task=asyncio.create_task))
    async with harness.client() as client:
        s = await study(harness, client)
        model = DownFor(1, [[assistant_message("back")]] * (1 + SETTLE_NUDGES), limit=5400)
        harness.app.state.workspace_models = lambda role: model
        ws = await workspace(client, s)
        session = await agent_session(client, s, ws["id"])
        url = f"{s.base}/{ws['id']}/sessions/{session['id']}/turns"
        assert (await client.post(url, json={"text": "go"}, headers=s.headers)).status_code == 202
        while not waits:
            await sleep(0.01)
        (end,) = [r for r in await records(harness, ws["id"]) if r.kind == "turn.finished"]
        assert (end.payload["status"], end.payload["reason"]) == (
            "interrupted", "provider_unavailable",
        )  # fmt: skip
        on = end.payload["resume_at"]
        assert on[11:16] in end.payload["summary"] and 5300 < waits[0] <= 5400
        assert await _status(harness, session) == "idle"  # the researcher may write meanwhile

        for task in list(continuity._tasks):  # the server stops, and starts again
            task.cancel()
        await sleep(0)
        waits.clear()
        assert await continuity.recover(harness.app.state) == 0
        while not waits:
            await sleep(0.01)
        assert 5300 < waits[0] <= 5400
        lifted.set()
        await settle(harness)
        assert await _statuses(harness, ws) == ["interrupted", "done"]


async def test_a_turn_lost_with_the_server_is_ended_and_taken_up(harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("ok")]] * 20)  # fmt: skip
        ws = await workspace(client, s)
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"])
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            row = await db.get(AgentSession, UUID(session["id"]))
            row.status, row.turn_id = "running", "lost-turn"
            await append_record(
                db, row.workspace_id, kind="turn.started", actor_kind="agent", actor_user_id=None,
                payload={"turn_id": "lost-turn", "role": "assistant", "text": "go"},
            )  # fmt: skip
            await append_record(
                db, row.workspace_id, kind="user.message.queued", actor_kind="user",
                actor_user_id=None, payload={"turn_id": "lost-turn", "text": "mind the units"},
            )  # fmt: skip
        assert await continuity.recover(harness.app.state) == 1
        await settle(harness)
        assert await _status(harness, session) == "idle"
        assert await _statuses(harness, ws) == ["done", "interrupted", "done"]
        assert "ended interrupted" in str(s.model.last_call.input)
        assert str(s.model.last_call.input).count("mind the units") == 1  # never read before
        assert await continuity.recover(harness.app.state) == 0


@pytest.mark.parametrize("ended", ["provider", "restart"])
async def test_a_restart_while_a_cut_turn_waits_to_go_on_does_not_lose_the_try(harness, ended):
    """The line said "I try again by myself" and nothing did."""
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("ok")]] * 9)
        ws = await workspace(client, s)
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"])
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            await append_record(
                db, UUID(ws["id"]), kind="turn.finished", actor_kind="agent",
                actor_user_id=UUID(s.session["user"]["id"]),
                payload={"turn_id": "cut", "session_id": session["id"], "role": "assistant",
                         "status": "interrupted", "resume_at": "2026-12-24T15:00:00+00:00",
                         "reason": continuity.RESTARTED if ended == "restart" else None},
            )  # fmt: skip
        assert await continuity.recover(harness.app.state) == 0
        assert UUID(ws["id"]) in continuity.going_on  # what the line reads
        await settle(harness)
        assert await _statuses(harness, ws) == ["done", "interrupted", "done"]
        assert UUID(ws["id"]) not in continuity.going_on


async def test_every_job_a_restart_cut_off_is_ended_on_the_record(harness):
    """A run read as running for four hours, a rehearsal for 42 minutes, a review for 16 and the
    checks for ever, while no process ran them."""
    async with harness.client() as client:
        s = await study(harness, client)
        ws = UUID((await workspace(client, s))["id"])
        start = {job.started: ({} if job.names == "attempt_id" else {"job_id": job.started})
                 for job in continuity.JOBS}  # fmt: skip
        async with study_writes(harness.app.state, ws) as db:
            for kind, payload in {**start, "job.queued": {"job_id": "held"}}.items():
                await append_record(
                    db, ws, kind=kind, actor_kind="user", actor_user_id=None, payload=payload
                )
            for kind in ("job.queued", "job.finished"):
                await append_record(
                    db, ws, kind=kind, actor_kind="user", actor_user_id=None,
                    payload={"job_id": "over"},
                )  # fmt: skip
        jobs = jobs_of(harness.app.state).tasks
        jobs["held"] = None  # this process runs it
        ended = await continuity.end_lost_jobs(harness.app.state)
        assert {r.kind for r in ended} == set(start) - {"job.queued"}
        del jobs["held"]
        (last,) = await continuity.end_lost_jobs(harness.app.state)
        assert last.payload["job_id"] == "held"
        assert await continuity.end_lost_jobs(harness.app.state) == []
        said = [r for r in await records(harness, str(ws))
                if r.payload.get("reason") == continuity.RESTARTED]  # fmt: skip
        assert sorted(r.kind for r in said) == sorted(j.lost for j in continuity.JOBS)
        assert all("server restarted" in r.payload["summary"] for r in said)


async def test_a_review_a_restart_cut_off_starts_again_and_spends_no_round(harness, monkeypatch):
    began: list[UUID] = []

    async def review(_app, workspace_id, _user):
        began.append(workspace_id)

    monkeypatch.setattr(phase_hooks, "_review", review)
    async with harness.client() as client:
        s, ws, _, _ = await _question(harness, client)
        here = UUID(ws["id"])
        opened = await client.post(
            f"{s.base}/{ws['id']}/runs", json={"title": "R"}, headers=s.headers
        )
        assert opened.status_code == 201, opened.text
        async with study_writes(harness.app.state, here) as db:
            run = await runs.open_run(db, here)
            await append_record(
                db, here, kind=reviews.STARTED, actor_kind="user",
                actor_user_id=UUID(s.session["user"]["id"]), payload={"run_id": run.id},
            )  # fmt: skip
        async with study_reads(harness.app.state) as db:
            assert reviews._active_attempt(await reviews._events(db, here, run))
        await continuity.recover(harness.app.state)
        await reviews.background_of(harness.app.state).settle()
        async with study_reads(harness.app.state) as db:
            events = await reviews._events(db, here, run)
    assert began == [here] and not reviews._active_attempt(events)
    assert reviews._rounds_used(events) == 0


async def _asked(harness, s, source, target):
    async with study_writes(harness.app.state, UUID(source["id"])) as db:
        made = await objects.create_request(
            db, await db.get(Workspace, UUID(source["id"])),
            await db.get(Workspace, UUID(target["id"])), kind="data_request",
            message="Say whether cons.price.idx names a case.", based_on=[],
            actor_user_id=UUID(s.session["user"]["id"]), extra={"why": "The dry run waits."},
        )  # fmt: skip
        await append_record(
            db,
            UUID(source["id"]),
            kind="design.request",
            actor_kind="agent",
            actor_user_id=None,
            payload={"request_id": made.object_id, "to": "data", "what": "the case"},
        )
    continuity.deliver(harness.app.state, UUID(target["id"]))
    return made.object_id


@pytest.mark.parametrize("done", [True, False])
async def test_a_request_reaches_the_other_assistant_and_its_answer_comes_back(
    harness, monkeypatch, done
):
    """Bench run 1221-220054-a301: Design asked Data five times and nobody read it."""
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        design = await workspace(client, s, kind="design", name="Design")
        harness.app.state.workspace_toolkits["design"] = lambda ctx: []
        asked: list[str] = []

        class Answers(ScriptedModel):
            async def stream_response(self, *args, **kwargs):
                text = str(kwargs.get("input", args[1:2]))
                asked.append(text)
                pending = "asks this Workspace (request " in text
                if pending and "answered" not in [r["what"] for r in log]:
                    log.append({"what": "answered"})
                    request_id = text.split("(request ")[1].split(")")[0]
                    self.enqueue([function_call("answer_request", {
                        "request_id": request_id, "done": done,
                        "answer": "It is a monthly index.",
                    }, call_id="a")])  # fmt: skip
                else:
                    self.enqueue([assistant_message("ok")])
                async for event in super().stream_response(*args, **kwargs):
                    yield event

        log: list[dict] = []
        model = Answers([])
        harness.app.state.workspace_models = lambda role: model
        # SQLite has no row lock on the audit chain: one Workspace works at a time here
        due: list[UUID] = []
        monkeypatch.setattr(continuity, "deliver", lambda _app, target: due.append(target))
        request_id = await _asked(harness, s, design, data)
        while due:
            await continuity._deliver(harness.app.state, due.pop(0))
            await settle(harness)
        told = await records(harness, design["id"])
        async with study_reads(harness.app.state) as db:
            pending = await pending_requests(db, UUID(design["id"]))
            status = await objects.status_of(db, UUID(s.project["id"]), request_id, 1)
    assert "The dry run waits." in asked[0]
    assert status == ("approved" if done else "rejected")
    (answer,) = [r.payload for r in told if r.kind == "request.answered"]
    assert answer["text"] == "It is a monthly index." and answer["done"] is done
    # what was not done stays open: Design plans around it or carries it as a limitation
    assert list(pending) == ([] if done else [request_id])
    assert sum("It is a monthly index." in text for text in asked) >= 1
    assert len([r for r in told if r.kind == "request.told"]) == 1


async def test_a_request_waits_for_the_turn_that_runs(harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("ok")]] * 20)
        data = await workspace(client, s)
        design = await workspace(client, s, kind="design", name="Design")
        session = await agent_session(client, s, data["id"])
        async with study_writes(harness.app.state, UUID(data["id"])) as db:
            (await db.get(AgentSession, UUID(session["id"]))).status = "waiting_approval"
        await _asked(harness, s, design, data)
        await settle(harness)
        assert not [r for r in await records(harness, data["id"]) if r.kind == "request.told"]
        async with study_writes(harness.app.state, UUID(data["id"])) as db:
            (await db.get(AgentSession, UUID(session["id"]))).status = "idle"
        await turn(harness, client, s, data["id"], session["id"])
        found = await records(harness, data["id"])
    assert len([r for r in found if r.kind == "request.told"]) == 1
    assert "names a case" in str(s.model.last_call.input)


async def test_a_session_a_failure_left_running_holds_nothing(harness):
    """The row says ``running`` and no turn runs here: a request is told, and the design and the
    question assistants go on, each in that same session."""
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("ok")]] * 40)
        app, user_id = harness.app.state, UUID(s.session["user"]["id"])
        left = {}
        for kind in ("data", "question", "design"):
            app.workspace_toolkits[kind] = lambda ctx: []
            left[kind] = await workspace(client, s, kind=kind, name=kind)
            session = await agent_session(client, s, left[kind]["id"])
            async with study_writes(app, UUID(left[kind]["id"])) as db:
                (await db.get(AgentSession, UUID(session["id"]))).status = "running"
            left[kind]["session"] = session["id"]
        await _asked(harness, s, left["design"], left["data"])
        await settle(harness)
        assert await phase_hooks._start(app, UUID(left["question"]["id"]), user_id, "go on")
        await settle(harness)
        await initiative._start(app, UUID(left["design"]["id"]), user_id, received=True)
        await settle(harness)
        for kind, ws in left.items():
            starts = await _starts(harness, ws)
            assert starts and {t["session_id"] for t in starts} == {ws["session"]}, kind


@pytest.mark.parametrize("approve", [True, False])
async def test_a_request_a_person_decides_before_the_assistant_hears_of_it(harness, approve):
    """Approved, the work is still to do, so the assistant is told; rejected, it is closed."""
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("ok")]] * 20)
        data = await workspace(client, s)
        design = await workspace(client, s, kind="design", name="Design")
        session = await agent_session(client, s, data["id"])
        async with study_writes(harness.app.state, UUID(data["id"])) as db:
            (await db.get(AgentSession, UUID(session["id"]))).status = "waiting_approval"
        request_id = await _asked(harness, s, design, data)
        decided = await client.post(
            f"{s.base}/{data['id']}/requests/{request_id}/decision",
            json={"approve": approve}, headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 200, decided.text
        await settle(harness)
        async with study_writes(harness.app.state, UUID(data["id"])) as db:
            (await db.get(AgentSession, UUID(session["id"]))).status = "idle"
        await turn(harness, client, s, data["id"], session["id"])
        await settle(harness)
        found = await records(harness, data["id"])
        asker = await records(harness, design["id"])
        async with study_reads(harness.app.state) as db:
            pending = await pending_requests(db, UUID(design["id"]))
    assert len([r for r in found if r.kind == "request.told"]) == (1 if approve else 0)
    # the one who asked hears of a no, once, and does not wait for an answer that never comes
    heard = [r.payload["text"] for r in asker if r.kind == "turn.started"]
    assert len([x for x in heard if f"Your request {request_id}" in x]) == (0 if approve else 1)
    assert len([r for r in asker if r.kind == "request.told"]) == (0 if approve else 1)
    assert list(pending) == ([request_id] if approve else [])


async def test_an_answer_told_late_comes_with_what_the_researcher_said_since(harness):
    """Bench run 1222-215342-eb60: Data's "no source gives the hour", told after the researcher had
    given it, took illness severity out of the main comparison again."""
    async with harness.client() as client:
        s = await study(harness, client)
        design = UUID((await workspace(client, s, kind="design", name="Design"))["id"])
        user = UUID(s.session["user"]["id"])
        async with study_writes(harness.app.state, design) as db:
            for kind, payload in (
                ("ask.resolved", {"question": "The size?", "answer": "Six points."}),
                ("request.answered", {"request_id": "r1", "done": True, "text": "No hour."}),
                ("ask.resolved", {"question": "The hour?", "answer": "At entry."}),
            ):
                await append_record(
                    db, design, kind=kind, actor_kind="agent", actor_user_id=user, payload=payload
                )
        async with study_reads(harness.app.state) as db:
            ((_, text, _),) = await continuity._untold(db, await db.get(Workspace, design))
    assert text.index("No hour.") < text.index("The hour? At entry.")
    assert "Six points." not in text


async def test_design_reads_what_came_back_and_who_is_waited_for(harness, monkeypatch):
    """A live design sent 24 requests to a Workspace that waited for its researcher, most of them
    one question in other words: the tool said neither what waits nor what was answered."""
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        design = await workspace(client, s, kind="design", name="Design")
        session = await agent_session(client, s, data["id"])
        here = UUID(design["id"])
        async with study_writes(harness.app.state, UUID(data["id"])) as db:
            (await db.get(AgentSession, UUID(session["id"]))).status = "waiting_approval"
        async with study_writes(harness.app.state, here) as db:
            back = {"request_id": "r1", "done": False, "text": "No unit."}
            await append_record(
                db, here, kind="request.answered", actor_kind="agent", actor_user_id=None,
                payload=back,
            )  # fmt: skip

        async def designs(_db, _id):
            return [N(data_workspace_id=data["id"], handoff=None)]

        monkeypatch.setattr(researcher.service, "designs_of", designs)
        context = N(app_state=harness.app.state, workspace_id=here, role="assistant", model="m",
                    user_id=UUID(s.session["user"]["id"]), session_id=None)  # fmt: skip
        tools = researcher.toolkit(context, None, None)
        ask = next(t for t in tools if t.name == "design_request")
        said = (await ask.fn(to="data", what="The unit?", why_text="To say it.", refs=[])).data
        with pytest.raises(Refused, match="typed in by hand"):
            await ask.fn(to="question", what="The level?", why_text="To say it.", refs=[])
        async with study_reads(harness.app.state) as db:
            before = await settled.note(db, await db.get(Workspace, here))
    assert 'could not be done: "No unit."' in before
    assert list(said["not_answered_yet"].values()) == ["The unit?"] and "held" in said


async def _question(harness, client, *, replies=30):
    s = await study(harness, client, steps=[[assistant_message("ok")]] * replies)
    harness.app.state.workspace_toolkits = None
    ws = await workspace(client, s, kind="question", name="Question")
    session = await agent_session(client, s, ws["id"])
    proposed = await client.post(
        f"{s.base}/{ws['id']}/question/questions",
        json={"text": "What share subscribes?", "kind": "describe", "family": "describe"},
        headers=s.headers,
    )
    assert proposed.status_code == 201, proposed.text
    return s, ws, session, proposed.json()["data"]["id"]


async def _starts(harness, ws):
    return [r.payload for r in await records(harness, ws["id"]) if r.kind == "turn.started"]


async def test_the_question_assistant_is_told_to_go_on_before_the_handoff(harness):
    async with harness.client() as client:
        s, ws, session, _ = await _question(harness, client)
        await turn(harness, client, s, ws["id"], session["id"])
    assert len(s.model.calls) == 2  # told once in the phase: said again, it answers the same
    assert "The study is in context" in str(s.model.last_call.input)


async def test_a_question_chosen_on_the_screen_sends_the_assistant_on_once(harness):
    async with harness.client() as client:
        s, ws, session, question = await _question(harness, client)
        choose = f"{s.base}/{ws['id']}/question/questions/{question}/choose"
        await turn(harness, client, s, ws["id"], session["id"])
        chosen = await client.post(choose, json={"reason": "the goal"}, headers=s.headers)
        assert chosen.status_code == 201, chosen.text
        await settle(harness)
        starts = await _starts(harness, ws)
    assert len(starts) == 2
    assert "chose the main question" in starts[1]["text"]


async def test_handing_on_too_early_sends_the_assistant_to_what_is_missing(harness):
    async with harness.client() as client:
        s, ws, session, _ = await _question(harness, client)
        await turn(harness, client, s, ws["id"], session["id"])
        runs = f"{s.base}/{ws['id']}/runs"
        (run,) = (await client.get(runs)).json()["data"]
        body = {"status": "completed", "handoff": True}
        refused = await client.post(f"{runs}/{run['id']}/finish", json=body, headers=s.headers)
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "REVIEW_REQUIRED"
        assert "is doing what is missing" in refused.json()["message"]
        await settle(harness)
        starts = await _starts(harness, ws)
        assert len(starts) == 2 and "it is not ready" in starts[1]["text"]
        assert not [r for r in await records(harness, ws["id"])
                    if r.object_kind == "question.handed"]  # fmt: skip
        # no model to start on: the refusal does not promise what will not happen
        harness.app.state.workspace_models = lambda role: None
        again = await client.post(f"{runs}/{run['id']}/finish", json=body, headers=s.headers)
        assert "is doing what is missing" not in again.json()["message"]


def test_the_preview_and_the_hand_on_read_the_same_repairs():
    """Bench run 1222-085959-1d88: the preview passed and the hand-on was refused three times."""
    from logos_data.record import MemoryRecord
    from logos_question import phases

    from management.workspace.question.routes import _handoff_terms

    class Record(MemoryRecord):
        pin_reason = None

    record = Record()
    question = record.append(Question(text="How many?", kind="describe", family="describe",
                                      proposed_by="agent:q", source="agent",
                                      ceiling="describe", main=True, chosen_by="p"))  # fmt: skip
    objection = {"subject": question.id, "text": "No population.", "evidence": [question.id],
                 "severity": "high", "rule": "meaning", "clear_when": "It is named."}  # fmt: skip
    review = record.append(Critique(state="done", on=[question.id], objections=[objection],
                                    basis_sha256=phases.review_basis(record)))  # fmt: skip
    same = question.model_dump(exclude={"id", "version", "population", "based_on"})
    record.append(Question(**same, version=2, population="clients", based_on=[question.id]))
    assert phases.critique_state(record) == "stale"
    assert _handoff_terms(record, None, None)["repair_note"] is None  # nothing was shown repaired
    assert _handoff_terms(record, None, "I changed it.")["repair_note"] is None
    record.append(Resolution(critique=review.id, objection=0, outcome="fixed", by="agent:q",
                             why="The population is named.", evidence=[question.id]))  # fmt: skip
    assert _handoff_terms(record, None, None)["repair_note"] == "#0: The population is named."
    assert _handoff_terms(record, None, "I named it.")["repair_note"] == "I named it."
