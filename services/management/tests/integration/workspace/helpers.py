"""A Study with Workspaces, a scripted model, a fake ``data`` toolkit with all three labels, and a
reader of a Workspace's event stream."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID

from agents.testing import ScriptedModel, function_call
from httpx import AsyncClient
from logos_agent import Result, tool
from sqlalchemy import select, text, update

from management.workspace import objects
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import study_writes
from management.workspace.turns import Turns, turns_of
from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

RAW_VALUE = "Pham Van Raw 1979-11-02"  # a raw value of a row: never in a record, audit or log


def change(kind: str, reason: str = "r", answers=(), evidence=(), whatever="", **given) -> dict:
    """One item of ``data_propose``."""
    return {"change": {"kind": kind, **given}, "reason": reason, "answers": list(answers),
            "evidence": list(evidence), "whatever_outcome": whatever}  # fmt: skip


def to_missing(column: str, value, means: str, **more) -> dict:
    return change("to_missing", columns=[column], values=[value], means=means, **more)


def propose(call_id: str, *items: dict):
    """A call that writes the recipe, one ``change`` for each step."""
    return function_call("data_propose", {"items": list(items)}, call_id=call_id)


class RecordedTurns(Turns):
    """The turns of the app, keeping every event the runtime sent, deltas too."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[dict] = []

    async def _run(self, app_state, session_id, runtime, workspace_id, events):
        async def tee():
            async for event in events:
                self.sent.append(event)
                yield event

        await super()._run(app_state, session_id, runtime, workspace_id, tee())


def data_toolkit(ran: list[str], gate: dict | None = None):
    """The tools of a fake ``data`` Workspace."""

    def kit(ctx):
        @tool(reads_outcome=False, changes_data=False, decision=False, title="Summarise {column}")
        def summarize(column: str) -> dict:
            """Summarize a column."""
            return {"count": {"n": 120}}

        @tool(reads_outcome=True, changes_data=False, decision=False, title="Outcome rate {group}")
        def outcome_rate(group: str) -> dict:
            """Share of positive outcomes in a group."""
            return {"n": 40, "positive": 12}

        @tool(
            reads_outcome=False,
            changes_data="rows",
            decision=False,
            words={"dropped"},
            title="Drop rows of {dataset}",
        )
        def drop_rows(dataset: str, rule: str) -> dict:
            """Drop the rows that match a rule."""
            ran.append(f"drop:{rule}")
            return {"dropped": {"n": 3}}

        @tool(reads_outcome=False, changes_data=False, decision=False, words={"rows", "name"})
        def peek(column: str) -> dict:
            """Peek at raw rows."""
            return {"rows": [{"name": RAW_VALUE}]}

        @tool(reads_outcome=False, changes_data=False, decision=False, words={"saved"})
        async def save_object(kind: str, object_id: str, based_on_id: str, based_on_version: int):
            """Save an object of this Workspace built on another object (empty id: a new one)."""
            made = await ctx.create_object(
                object_kind=kind,
                data={"n": 1},
                object_id=object_id or None,
                based_on=[{"kind": None, "id": based_on_id, "version": based_on_version}],
            )
            return Result({"saved": {"n": 1}}, refs=[made])

        @tool(reads_outcome=False, changes_data=False, decision=False)
        async def slow(group: str) -> dict:
            """A slow count."""
            gate["started"].set()
            await gate["release"].wait()
            ran.append("slow")
            return {"n": 5}

        return [summarize, outcome_rate, drop_rows, peek, save_object, slow]

    return kit


async def study(harness: Harness, client: AsyncClient, *, steps=(), email="lead@example.com"):
    """A signed-in researcher with a project; the model answers with ``steps``."""

    async def signed_in():
        session = await login(harness, client, uid=email.split("@")[0], email=email)
        return session, await create_project(client, session)

    session, project = await harness.remembered(client, ("study", email), signed_in)
    ran: list[str] = []
    gate = {"started": asyncio.Event(), "release": asyncio.Event()}
    model = ScriptedModel(list(steps))
    harness.app.state.workspace_models = lambda role: model
    harness.app.state.workspace_toolkits = {"data": data_toolkit(ran, gate)}
    tee = harness.app.state.workspace_turns = RecordedTurns()
    return SimpleNamespace(
        session=session,
        project=project,
        base=f"{PROJECTS}/{project['id']}/workspaces",
        headers=mutation_headers(session["csrf_token"]),
        ran=ran,
        gate=gate,
        model=model,
        tee=tee,
    )


async def workspace(client: AsyncClient, s, kind="data", name="Data A") -> dict:
    response = await client.post(s.base, json={"kind": kind, "name": name}, headers=s.headers)
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def open_run(client, s, workspace_id: str, title="Study") -> str:
    """Open a Run of the Workspace on nothing yet, for a test that is not about how one starts:
    all work is a Run's. What the test recorded in the Workspace before it becomes the Run's."""
    from management.workspace.runs import start_run

    app_state = client._transport.app.state
    async with study_writes(app_state, UUID(workspace_id)) as db:
        row = await db.get(Workspace, UUID(workspace_id))
        run = await start_run(
            db, app_state, row, actor_user_id=UUID(s.session["user"]["id"]), title=title
        )
        if db.get_bind().dialect.name == "postgresql":
            # the Study Record is only added to there: this stands in for work done in the Run
            await db.execute(text("SET LOCAL session_replication_role = replica"))
        await db.execute(
            update(StudyRecord)
            .where(StudyRecord.workspace_id == row.id, StudyRecord.run_id.is_(None),
                   StudyRecord.kind.not_in(("object.proposed", "object.transitioned")))
            .values(run_id=run.id)
            .execution_options(synchronize_session=False)
        )  # fmt: skip
        return run.id


@asynccontextmanager
async def writes_in_run(harness: Harness, workspace_id: str) -> AsyncIterator:
    """Write as a request of the open Run does: what is kept outside it, its agent never sees."""
    from management.workspace.run_scope import requested_run, selected_run_id

    async with harness.factory() as db:
        run_id = await selected_run_id(db, UUID(workspace_id))
    token = requested_run.set((UUID(workspace_id), run_id))
    try:
        async with study_writes(harness.app.state, UUID(workspace_id)) as db:
            yield db
    finally:
        requested_run.reset(token)


async def agent_session(client, s, workspace_id: str, role="assistant") -> dict:
    """A session of the Workspace, in its open Run: one is opened when there is none."""
    body = {"role": role}
    url = f"{s.base}/{workspace_id}/sessions"
    response = await client.post(url, json=body, headers=s.headers)
    if response.status_code == 409 and "RUN_ID_REQUIRED" in response.text:
        await open_run(client, s, workspace_id)
        response = await client.post(url, json=body, headers=s.headers)
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def settle(harness: Harness) -> None:
    """Wait for every turn running in the app to end, and every check of an answer."""
    from management.workspace.answer_check import checks_of
    from management.workspace.continuity import _tasks as continuing
    from management.workspace.question.phase_hooks import _starting as question_starting
    from management.workspace.walk import _tasks as walks

    turns = turns_of(harness.app.state)
    for _ in range(200):
        tasks = [r.task for r in turns.running.values()] + list(checks_of(harness.app.state))
        # a Design turn the platform starts by itself, when a package arrives or a turn ends
        tasks += list(getattr(harness.app.state, "design_initiative_tasks", {}).values())
        tasks += [*question_starting, *continuing, *walks]
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)
    raise AssertionError("turns kept running")


async def quiet(harness: Harness) -> None:
    """Nothing runs beside: SQLite has no row lock, so what a plan or a publication starts by
    itself would write the same record, or the same link of the audit chain, as the test."""
    from management.workspace.data.jobs import jobs_of
    from management.workspace.record import work_of

    jobs = jobs_of(harness.app.state)
    await settle(harness)
    # one that ends may start a turn, and that another
    while beside := [*jobs.tasks.values(), *(
        t for t in asyncio.all_tasks() if t.get_name().startswith(work_of(""))
    )]:  # fmt: skip
        await asyncio.gather(*beside, return_exceptions=True)
        await settle(harness)


async def turn(harness, client, s, workspace_id: str, session_id: str, text="go") -> str:
    response = await client.post(
        f"{s.base}/{workspace_id}/sessions/{session_id}/turns",
        json={"text": text},
        headers=s.headers,
    )
    assert response.status_code == 202, response.text
    await settle(harness)
    return response.json()["data"]["turn_id"]


async def records(harness: Harness, workspace_id: str) -> list[StudyRecord]:
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(StudyRecord)
                .where(StudyRecord.workspace_id == UUID(str(workspace_id)))
                .order_by(StudyRecord.seq)
            )
        )


async def make_object(harness, workspace_id: str, kind: str, *, object_id=None, based_on=()):
    """An object (or a new version) committed in a Workspace, as its stage would write it."""
    async with study_writes(harness.app.state) as db:
        ws = await db.get(Workspace, UUID(str(workspace_id)))
        row = await objects.create_object(
            db,
            ws,
            object_kind=kind,
            data={"n": 120, "mean": 3.5},
            status="committed",
            actor_kind="user",
            actor_user_id=None,
            object_id=object_id,
            based_on=based_on,
        )
        return objects.ref(kind, row.object_id, row.version)


class EventStream:
    def __init__(self, messages: asyncio.Queue) -> None:
        self.messages = messages
        self.buffer = b""

    async def frame(self, timeout: float = 10) -> str:
        while b"\n\n" not in self.buffer:
            message = await asyncio.wait_for(self.messages.get(), timeout=timeout)
            assert message["type"] == "http.response.body"
            self.buffer += message.get("body", b"")
            if not message.get("more_body", False) and b"\n\n" not in self.buffer:
                raise AssertionError("Stream ended before another event")
        frame, self.buffer = self.buffer.split(b"\n\n", 1)
        return frame.decode()

    async def record(self) -> tuple[int, dict]:
        """The next record frame, skipping keep-alives and deltas."""
        while True:
            frame = await self.frame()
            if frame.startswith("event: record\n"):
                lines = dict(line.split(": ", 1) for line in frame.split("\n"))
                return int(lines["id"]), json.loads(lines["data"])


@asynccontextmanager
async def open_stream(
    harness: Harness, client: AsyncClient, path: str, headers: dict | None = None
) -> AsyncIterator[tuple[dict, EventStream]]:
    """The real ASGI stream (HTTPX's in-process transport buffers forever)."""
    request = client.build_request("GET", path, headers={"Origin": ORIGIN, **(headers or {})})
    messages: asyncio.Queue = asyncio.Queue()
    disconnected = asyncio.Event()
    sent = False

    async def receive() -> dict:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        await messages.put(message)

    task = asyncio.create_task(
        harness.app(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": request.url.path,
                "raw_path": request.url.path.encode(),
                "root_path": "",
                "query_string": request.url.query,
                "headers": [(name.lower(), value) for name, value in request.headers.raw],
                "client": ("127.0.0.1", 12345),
                "server": ("test", 80),
            },
            receive,
            send,
        )
    )
    try:
        started = await asyncio.wait_for(messages.get(), timeout=5)
        assert started["type"] == "http.response.start"
        yield started, EventStream(messages)
    finally:
        disconnected.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# ---- the Working Revision: the only store of steps -------------------------------------------


async def read_names(client: AsyncClient, s, dataset_id: str, personal=()) -> None:
    """Somebody read the column names: ``personal`` hold personal data and the others do not."""
    url = f"{PROJECTS}/{s.project['id']}/datasets/{dataset_id}/personal-columns"
    held = (await client.get(url)).json()["data"]["columns"]
    changes = [{"column": c["column"], "personal": c["column"] in personal} for c in held]
    answer = await client.put(url, json={"columns": changes}, headers=s.headers)
    assert answer.status_code == 200, answer.text


async def intake_of(client: AsyncClient, s, dataset: dict, *, personal=()) -> str:
    """The id of the intake version an upload made. Its column names are read, ``personal`` named,
    so its values may be shown; with None nobody has read them."""
    if personal is not None:
        await read_names(client, s, dataset["id"], personal)
    answer = await client.get(
        f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions", params={"kind": "intake"}
    )
    assert answer.status_code == 200, answer.text
    (intake,) = answer.json()["data"]
    return intake["id"]


async def open_data(client, s, ws: dict, version_id: str, outcome=None, purpose="predict_or_test"):
    """Open a data Workspace from a dataset version: revision 1 of its recipe, with no step."""
    answer = await client.post(
        f"{s.base}/{ws['id']}/data/open",
        json={"version_id": version_id, "purpose": purpose, "outcome": outcome},
        headers=s.headers,
    )
    assert answer.status_code == 201, answer.text
    return answer.json()["data"]["revision"]


async def latest_revision(harness: Harness, ws: dict) -> int:
    rows = await records(harness, ws["id"])
    return max(r.version for r in rows if r.object_kind == "recipe")


async def add_step(harness, client, s, ws: dict, **step):
    """Propose a step on the latest revision; the answer is the HTTP response."""
    number = await latest_revision(harness, ws)
    return await client.post(
        f"{s.base}/{ws['id']}/data/revisions/{number}/steps", json=step, headers=s.headers
    )


async def approve_step(harness, client, s, ws: dict, step_id: str, reason=None):
    number = await latest_revision(harness, ws)
    return await client.post(
        f"{s.base}/{ws['id']}/data/revisions/{number}/steps/{step_id}/approve",
        json={"reason": reason},
        headers=s.headers,
    )


async def verify(harness: Harness, client: AsyncClient, s, base: str) -> dict:
    """Verify the clean version of the data Workspace whose routes are at ``base`` and let the
    critique that follows it run: what a publication needs (the Verify phase). The result."""
    from management.workspace.data.jobs import jobs_of
    from management.workspace.review import background_of

    answer = await client.post(f"{base}/verify", json={}, headers=s.headers)
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    await background_of(harness.app.state).settle()
    job = (await client.get(f"{base}/jobs/{answer.json()['data']['id']}")).json()["data"]
    assert job["status"] == "finished", job
    return job["result"]


async def at_phase(harness: Harness, workspace_id: str, key: str) -> None:
    """Put the data Workspace in phase ``key``, as if the researcher had moved there: for a test
    of the work of a phase, not of the moves (the phases' own tests make those through the API)."""
    from logos_data.objects import PhaseEntered
    from logos_dataset.phases import PLAN

    from management.workspace.data.jobs import jobs_of
    from management.workspace.record import Actor

    def put(record) -> None:
        number = sum(1 for e in record.items(PhaseEntered) if e.plan == "data") + 1
        record.append(PhaseEntered(plan="data", phase=key, from_phase=PLAN.current(record),
                                   by="test", number=number))  # fmt: skip

    await jobs_of(harness.app.state).run(
        harness.app.state, UUID(workspace_id), put, Actor("user", None, None)
    )


def phases_url(base: str) -> str:
    """The platform's phases of the Workspace whose kind's routes are at ``base``."""
    return base.rsplit("/", 1)[0] + "/phases"


async def hand_on(harness, client: AsyncClient, s, workspace_id: str, run_id=None) -> dict:
    """Publish a question Workspace's handoff the one way there is: in a Run (one opens when none
    is given), after the independent review, by completing the Run. Returns the published
    ``question.handed`` object (``document``, ``document_sha256``, ``run_id``)."""
    runs_url = f"{s.base}/{workspace_id}/runs"
    if run_id is None:
        made = await client.post(runs_url, json={"title": "Hand on"}, headers=s.headers)
        assert made.status_code == 201, made.text
        run_id = made.json()["data"]["id"]
    reviewed = await client.post(f"{s.base}/{workspace_id}/question/critique", headers=s.headers)
    assert reviewed.status_code == 201, reviewed.text
    done = await client.post(
        f"{runs_url}/{run_id}/finish", json={"status": "completed"}, headers=s.headers
    )
    assert done.status_code == 200, done.text
    handed = [r for r in await records(harness, workspace_id)
              if r.object_kind == "question.handed" and r.kind == "object.committed"]  # fmt: skip
    return handed[-1].payload["data"]
