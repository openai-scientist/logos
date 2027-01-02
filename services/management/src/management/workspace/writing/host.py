"""The writing engine (``stages/writing``) inside this process, as a job of a Writing Workspace.

The engine writes a paper in its own steps and asks its researcher at its own gates; it speaks to
the platform through four calls: an input to read, events, a file it made and, never here, a
computation. This module is that platform over what the Workspace already has. The inputs and the
files are kept in the file store, each file told on the record; the questions, the answers and the
end are records; the engine's own events stay with its run on disk and are read there.

One job follows one run of the engine (``continuity.JOBS``): it books what the models cost, takes
the run up again after an outage or a restart, and cancels it once the Workspace's Run is over."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from logos_agent import Role
from logos_contract import (
    CONTRACT_VERSION,
    PLATFORM_EXPERIMENT_RESULT,
    ArtifactMeta,
    GateAnswer,
    InteractionMode,
    ModelConfig,
    Models,
    Phase,
    RunCreateRequest,
    RunResumeRequest,
)
from logos_contract.artifacts.hypothesis import HYPOTHESIS_EVIDENCE
from logos_contract.artifacts.locked_plans import PLATFORM_LOCKED_PLANS
from logos_engine.runtime import RunManager, Settings
from logos_engine.runtime.manager import ApiError
from logos_writing.client import make_client_factory
from logos_writing.engine import build_spec
from pydantic import SecretStr, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import continuity, run_scope, runs
from management.workspace.configuration import model_config
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes, work_of
from management.workspace.turns import ensure_turn_allowed, spending_of
from management.workspace.writing import service

Json = dict[str, Any]
logger = logging.getLogger("management.workspace.writing")
#: the work of a job that follows the engine, beside ``engine.OUTLINE`` and the others
MANUSCRIPT = "manuscript"
FILE, ASKED, ANSWERED = "writing.file", "writing.asked", "writing.answered"
#: a manuscript that waits for the journal it is written to, before its engine starts
WAITS = "writing.journal_asked"
#: the events that come before the engine's own: the journal is asked for, then chosen
LEAD = 2
#: seconds between two looks at whether the Workspace's Run is still open
LOOK_AGAIN = 10.0
#: tokens one paper may use at most: the project's own budget is what is meant to end it
MOST_TOKENS = 60_000_000
#: how a Workspace writes: the sections written freely, one way each, one reader and one round.
#: A step asks a few calls at once: a burst of sixteen met the provider's rate limit, and every
#: call then waited out its pause.
SETTINGS: Json = {
    "section_writing": "free", "free_fallback": False, "planned_alternatives": False,
    "lay_summary": False, "line_numbers": False, "review_passes": 1, "review_rounds": 1,
    "parallel_calls": 4,
}  # fmt: skip
#: the efforts the engine's client sends; a higher one of the Workspace is sent as its highest
_EFFORT = {"none": None, "xhigh": "high", "max": "high"}

#: the jobs this process follows, by id
_tasks: dict[str, asyncio.Task | None] = {}


def held() -> set[str]:
    return set(_tasks)


async def settle() -> None:
    """Wait for every run being followed in this process (tests)."""
    while running := [t for t in _tasks.values() if t is not None]:
        await asyncio.gather(*running, return_exceptions=True)


# ---- the platform the engine speaks to ---------------------------------------------------------


class Host:
    """The engine's run manager of this app and the platform side of its calls."""

    def __init__(self, app_state) -> None:
        self.app_state = app_state
        root = Path(app_state.settings.storage_local_root) / "writing-runs"
        key = secrets.token_urlsafe(32)
        spec = getattr(app_state, "writing_spec", None) or build_spec(root)
        clients = getattr(app_state, "writing_clients", None) or make_client_factory()
        self.manager = RunManager(
            spec, clients, Settings(service_key=SecretStr(key), runs_root=root),
            transport=httpx.MockTransport(self._handle),
        )  # fmt: skip
        self.wake: dict[str, asyncio.Event] = {}
        #: the manuscripts a person paused: an outage is taken up again, a pause is not
        self.paused: set[str] = set()
        self.closing = False

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        """``/<workspace>/<run>/inputs/<name>``, ``…/events`` and ``…/artifacts``."""
        workspace_id, key, what, *name = request.url.path.strip("/").split("/")
        store = self.app_state.file_store
        if request.method == "GET" and what == "inputs":
            body = b"".join([x async for x in store.open(_input(workspace_id, key, name[0]))])
            return httpx.Response(200, content=body)
        if what == "events":
            self.woken(key).set()
            last = max(e["source_seq"] for e in json.loads(request.content)["events"])
            return httpx.Response(200, json={"delivered_seq": last})
        if what == "artifacts":
            return await self._file(request, UUID(workspace_id), key)
        return httpx.Response(404, json={"code": "NOT_FOUND"})

    def woken(self, key: str) -> asyncio.Event:
        return self.wake.setdefault(key, asyncio.Event())

    async def _file(self, request: httpx.Request, workspace_id: UUID, key: str) -> httpx.Response:
        raw = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
        message = BytesParser(policy=default).parsebytes(raw + request.content)
        parts = {
            p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
            for p in message.iter_parts()
        }
        meta, body = ArtifactMeta.model_validate_json(parts["meta"]), parts["file"]
        if hashlib.sha256(body).hexdigest() != meta.sha256.lower():
            return httpx.Response(422, json={"code": "SHA256_MISMATCH"})
        made = str(uuid4())
        path = f"workspaces/{workspace_id}/writing/{key}/{made}/{Path(meta.filename).name}"
        # the engine sends it from a task of its own, which knows no Run
        async with study_reads(self.app_state, workspace_id) as db:
            run_id = await _run_of(db, workspace_id, key)
            if run_id and await run_scope.finished_run(db, workspace_id, run_id):
                return httpx.Response(409, json={"code": "RUN_FINISHED"})
        await store_bytes(self.app_state.file_store, path, body)
        async with _writes(self.app_state, workspace_id, run_id) as db:
            await append_record(
                db, workspace_id, kind=FILE, actor_kind="platform", actor_user_id=None,
                actor_label="platform:writing",
                payload={"summary": meta.filename, "manuscript": key, "file_id": made,
                         "filename": meta.filename, "schema": meta.schema_id,
                         "version": meta.version, "primary": meta.primary,
                         "media_type": meta.media_type, "sha256": meta.sha256,
                         "size_bytes": len(body), "storage_key": path},
            )  # fmt: skip
        return httpx.Response(201, json={"artifact_id": made})


@asynccontextmanager
async def _writes(app_state, workspace_id: UUID, run_id: str | None):
    with run_scope.in_run(workspace_id, run_id):
        async with study_writes(app_state, workspace_id) as db:
            yield db


async def _run_of(db: AsyncSession, workspace_id: UUID, key: str) -> str | None:
    """The Run a manuscript is written in."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == service.STARTED)
        .execution_options(include_all_runs=True)
    )
    return next((r.payload["run_id"] for r in rows if r.payload.get("manuscript") == key), None)


def _input(workspace_id: UUID | str, key: str, name: str) -> str:
    return f"workspaces/{workspace_id}/writing/{key}/inputs/{name}"


async def store_bytes(store, path: str, body: bytes) -> None:
    async def once() -> AsyncIterator[bytes]:
        yield body

    await store.put(path, once())


async def host_of(app_state) -> Host:
    """The one host of this app, its runs on disk read once."""
    lock = getattr(app_state, "writing_host_lock", None)
    if lock is None:
        lock = app_state.writing_host_lock = asyncio.Lock()
    async with lock:
        found = getattr(app_state, "writing_host", None)
        if found is None:
            found = Host(app_state)
            await found.manager.startup()
            app_state.writing_host = found
    return found


async def close(app_state) -> None:
    """Stop the runs with the server: the next start takes them up where they were."""
    if found := getattr(app_state, "writing_host", None):
        found.closing = True
        followed = [t for t in _tasks.values() if t is not None]
        for task in followed:
            task.cancel()
        await asyncio.gather(*followed, return_exceptions=True)
        await found.manager.shutdown()


async def models_of(app_state, workspace_id: UUID) -> Models:
    """The Workspace's own models: the assistant writes and the critic checks. The engine reads
    its paper with a second model, never the one that wrote it."""

    async def one(role: Role) -> ModelConfig | None:
        config = await model_config(app_state, workspace_id, role)
        if config is None:
            return None
        effort = _EFFORT.get(config.reasoning_effort, config.reasoning_effort)
        return ModelConfig(
            provider="openai_compatible", base_url=config.base_url, model=config.model,
            api_key=SecretStr(config.api_key),
            extra={"timeout_sec": 600, "deadline_sec": 1200, "max_tokens": 32_000,
                   **({"reasoning_effort": effort} if effort else {})},
        )  # fmt: skip

    writer, reader = await one(Role.ASSISTANT), await one(Role.CRITIC)
    if writer is None:
        raise APIError(503, "AGENT_UNAVAILABLE", "The agent model is not configured")
    if reader is None or reader.identity == writer.identity:
        raise APIError(
            409, "NO_INDEPENDENT_READER", "The paper is checked by a model that did not write it: "
            "set a critic model other than the assistant's in the settings",
        )  # fmt: skip
    return Models(stage=writer, review=reader)


# ---- a manuscript: started, answered, followed -------------------------------------------------


async def start(
    app_state, workspace: Workspace, user_id: UUID, *, documents: tuple[Json, Json, Json],
    plans: list[Json], source: Json, summary: str, extra: Mapping[str, Json] | None = None,
    key: str | None = None,
) -> str:  # fmt: skip
    """Write a paper from the three documents of ``bridge`` (the experiment result package, the
    research case, the literature) and the locked ``plans``. ``source`` says which packages they
    were built from; ``extra`` holds other inputs of the engine, by schema (a journal's frame);
    ``key`` is the manuscript that waited for its journal. Gives the manuscript's key."""
    async with study_reads(app_state, workspace.id) as db:
        await ensure_turn_allowed(app_state, db, workspace.project_id)
    models = await models_of(app_state, workspace.id)
    host, key = await host_of(app_state), key or str(uuid4())
    erp, case, evidence = documents
    inputs = {PLATFORM_EXPERIMENT_RESULT: erp, HYPOTHESIS_EVIDENCE: evidence, **(extra or {})}
    if plans:
        inputs[PLATFORM_LOCKED_PLANS] = {"plans": plans}
    base, refs = f"http://workspace.local/{workspace.id}/{key}", []
    for n, (schema, body) in enumerate(inputs.items(), start=1):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        await store_bytes(app_state.file_store, _input(workspace.id, key, f"{n}.json"), data)
        refs.append({
            "artifact_id": f"{key}-{n}", "schema": schema, "version": 1,
            "sha256": hashlib.sha256(data).hexdigest(),
            "download_url": f"{base}/inputs/{n}.json",
            "primary": schema == PLATFORM_EXPERIMENT_RESULT})  # fmt: skip
    request = RunCreateRequest(
        contract_version=CONTRACT_VERSION, platform_run_id=key, stage_run_id=key,
        models=models, stage_key=host.manager.spec.engine_key,
        interaction_mode=InteractionMode.light,
        inputs={"artifacts": refs, "params": {"case": case}},
        token_budget=MOST_TOKENS, callback_url=base, settings=SETTINGS,
    )  # fmt: skip
    job = {"job_id": key, "work": MANUSCRIPT, "manuscript": key, "attempt_id": key,
           "source": source, "summary": summary}  # fmt: skip
    async with study_writes(app_state, workspace.id) as db:
        row = await db.get(Workspace, workspace.id, with_for_update=True)
        if (await service.state_of(db, row))["running"] is not None:
            raise APIError(409, "WRITING_RUNNING", "The paper is being written: wait for it")
        within = await runs.ensure_open(db, app_state, row, actor_user_id=user_id, title="Writing")
        job["run_id"] = within.id
        _tasks[key] = None  # held from before the start is written
        try:
            await _started(db, row.id, user_id, job)
        except BaseException:
            _tasks.pop(key, None)
            raise
    _follow(app_state, host, workspace, user_id, job, request)
    return key


async def ask_journal(
    app_state, workspace: Workspace, user_id: UUID, *, studies: Json | None, methods: list[str],
    source: Json, summary: str,
) -> str:  # fmt: skip
    """A manuscript that waits for its journal: nothing is written before it is chosen. Gives its
    key, which it keeps once it starts. ``methods``: what the study's record names, of which the
    bank may ask the design."""
    key = str(uuid4())
    async with study_writes(app_state, workspace.id) as db:
        row = await db.get(Workspace, workspace.id, with_for_update=True)
        if (await service.state_of(db, row))["running"] is not None:
            raise APIError(409, "WRITING_RUNNING", "The paper is being written: wait for it")
        within = await runs.ensure_open(db, app_state, row, actor_user_id=user_id, title="Writing")
        await append_record(
            db, row.id, kind=WAITS, actor_kind="user", actor_user_id=user_id,
            payload={"summary": summary, "job_id": key, "work": MANUSCRIPT, "manuscript": key,
                     "attempt_id": key, "run_id": within.id, "source": source,
                     "studies": studies, "methods": methods},
        )  # fmt: skip
    return key


async def _started(db: AsyncSession, workspace_id: UUID, user_id: UUID | None, job: Json) -> None:
    await append_record(
        db, workspace_id, kind=service.STARTED, payload=job, actor_user_id=user_id,
        actor_kind="platform" if job.get("again") else "user",
    )  # fmt: skip


async def go_on(app_state, workspace: Workspace, user_id: UUID | None, last: Json) -> None:
    """Follow a manuscript again that a restart or an outage left: a new job on the same run."""
    host = await host_of(app_state)
    if last["manuscript"] not in host.manager.by_stage_run:
        raise APIError(409, "WRITING_LOST", "What this paper had is no longer on this server: "
                       "write it again")  # fmt: skip
    async with study_reads(app_state, workspace.id) as db:
        await service.still_usable(db, workspace.project_id, last["source"])
    job = {**last, "job_id": str(uuid4()), "again": True, "summary": "The writing goes on."}
    host.paused.discard(last["manuscript"])
    _tasks[job["job_id"]] = None
    run_scope.requested_run.set((workspace.id, last["run_id"]))
    try:
        async with study_writes(app_state, workspace.id) as db:
            row = await db.get(Workspace, workspace.id, with_for_update=True)
            if (now := (await service.state_of(db, row))["running"]) and now["job_id"] in _tasks:
                raise APIError(409, "WRITING_RUNNING", "The paper is being written: wait for it")
            await runs.may_work(db, workspace.id, "code")
            await _started(db, workspace.id, user_id, job)
    except BaseException:
        _tasks.pop(job["job_id"], None)
        raise
    _follow(app_state, host, workspace, user_id, job)


def _follow(app_state, host: Host, workspace: Workspace, user_id, job: Json, request=None) -> None:
    follower = Follower(app_state, host, workspace, user_id, job)
    task = asyncio.create_task(follower.run(request), name=work_of(workspace.id))
    _tasks[job["job_id"]] = task
    task.add_done_callback(lambda _: _tasks.pop(job["job_id"], None))


class Follower:
    """One job: the run of the engine from here to its end, a cut or the Workspace's stop."""

    def __init__(self, app_state, host: Host, workspace: Workspace, user_id, job: Json) -> None:
        self.app_state, self.host, self.job, self.user_id = app_state, host, job, user_id
        self.workspace_id, self.project_id = workspace.id, workspace.project_id
        self.cuts, self.step = 0, None

    async def run(self, request: RunCreateRequest | None) -> None:
        manager = self.host.manager
        try:
            if request is not None:
                await manager.create(request)
            self.run_id = manager.by_stage_run[self.job["manuscript"]]
            ended = await self._to_the_end()
        except asyncio.CancelledError:
            if self.host.closing:
                raise  # the next start of the server takes it up
            await self._cancel()
            await self._end(service.FAILED, {"code": "STOPPED", "message": "it was stopped",
                                             "summary": "The writing was stopped."})  # fmt: skip
            raise
        except Exception as error:  # noqa: BLE001 - recorded: the person may ask for it again
            if not isinstance(error, (APIError, ApiError)):
                logger.warning("the writing failed: %s", type(error).__name__)
            said = getattr(error, "message", None) or type(error).__name__
            ended = service.FAILED, {"code": getattr(error, "code", None), "message": said,
                                     "summary": f"The writing stopped: {said}"}  # fmt: skip
        await self._end(*ended)

    async def _to_the_end(self) -> tuple[str, Json]:
        manager, woken = self.host.manager, self.host.woken(self.job["manuscript"])
        looked = 0.0
        while True:
            woken.clear()
            if time.monotonic() - looked >= LOOK_AGAIN:
                looked = time.monotonic()
                await self._allowed()
            state = manager.state(self.run_id)
            await self._book()
            if state.step_key != self.step:  # it moved on: an outage before is over
                self.cuts, self.step = 0, state.step_key
            if state.phase == Phase.awaiting_researcher and state.open_gate is not None:
                await self._asked(state.open_gate)
            elif state.phase == Phase.paused:
                if self.job["manuscript"] in self.host.paused:
                    return service.FAILED, {"code": "PAUSED", "message": "it was paused",
                                            "summary": "The writing was paused."}  # fmt: skip
                await self._take_up()
                continue
            elif state.phase == Phase.failed:
                said = state.failure.message
                return service.FAILED, {"code": state.failure.code, "message": said,
                                        "summary": f"The writing stopped: {said}"}  # fmt: skip
            elif state.phase == Phase.cancelled:
                return service.FAILED, {"code": "STOPPED", "message": "it was stopped",
                                        "summary": "The writing was stopped."}  # fmt: skip
            elif state.phase == Phase.published:
                await manager.outbox.wait_idle()
                return service.DONE, {"summary": "The paper is written."}
            try:
                await asyncio.wait_for(woken.wait(), LOOK_AGAIN)
            except TimeoutError:
                continue

    async def _allowed(self) -> None:
        """The paper goes on only in the Run it was started in, and within the project's budget:
        past the budget it waits, to go on once the budget is raised."""
        async with study_reads(self.app_state, self.workspace_id) as db:
            if await run_scope.finished_run(db, self.workspace_id, self.job["run_id"]):
                await self._cancel()
                raise APIError(409, "RUN_REPLACED", "The Run it was written in is over")
            try:
                await ensure_turn_allowed(self.app_state, db, self.project_id)
            except APIError:
                await self.host.manager.pause(self.run_id)
                raise

    async def _take_up(self) -> None:
        """Go on with a run that was cut: at once after a restart, later and later while the
        provider is out, and no more once it stayed out."""
        if self.cuts > len(continuity.DELAYS):
            raise APIError(503, "AGENT_UNAVAILABLE", "The model's provider did not answer: ask to "
                           "go on with the writing later")  # fmt: skip
        if self.cuts:
            await asyncio.sleep(continuity.DELAYS[self.cuts - 1])
        self.cuts += 1
        models = await models_of(self.app_state, self.workspace_id)
        await self.host.manager.resume(self.run_id, RunResumeRequest(models=models))

    async def _cancel(self) -> None:
        try:
            await self.host.manager.cancel(self.run_id)
        except (ApiError, AttributeError):  # it ended meanwhile, or was never made
            return

    async def _book(self) -> None:
        """What the models used so far, into the project's costs: the totals of the run."""
        used = self.host.manager.get(self.run_id).store.record.usage
        if not used or used == getattr(self, "booked", None):
            return
        models = self.host.manager.get(self.run_id).store.request.models
        # the tokens are spent, also when the Run ended meanwhile and takes no more records
        async with _writes(self.app_state, self.workspace_id, None) as db:
            for role, count in used.items():
                config = getattr(models, role, None)
                total = {k: int(count.get(k, 0)) for k in ("input_tokens", "output_tokens")}
                await spending_of(self.app_state).record_usage(
                    db, self.project_id, UUID(self.job["manuscript"]),
                    user_id=self.user_id, report=sum(total.values()), role=f"writing_{role}",
                    model=config.model if config else None, **total,
                )  # fmt: skip
        self.booked = json.loads(json.dumps(used))

    async def _asked(self, gate) -> None:
        """The question the writing asks, on the record once."""
        async with study_writes(self.app_state, self.workspace_id) as db:
            held = await _of_manuscript(db, self.workspace_id, self.job["manuscript"], (ASKED,))
            if any(r.payload["gate"]["gate_id"] == gate.gate_id for r in held):
                return
            await self._append(db, ASKED, {
                "summary": " ".join((gate.header or gate.prompt).split())[:300],
                "gate": gate.model_dump(mode="json")})  # fmt: skip

    async def _append(self, db: AsyncSession, kind: str, payload: Json) -> None:
        about = {k: self.job[k] for k in ("job_id", "run_id", "attempt_id", "manuscript")}
        await append_record(
            db, self.workspace_id, kind=kind, payload={**about, **payload}, actor_kind="platform",
            actor_user_id=self.user_id, actor_label="platform:writing",
        )  # fmt: skip

    async def _end(self, kind: str, said: Json) -> None:
        """The end of the job. The database may be what failed, so it is tried again."""
        for wait in (*continuity.DELAYS, None):
            try:
                async with study_reads(self.app_state, self.workspace_id) as db:
                    if await run_scope.finished_run(db, self.workspace_id, self.job["run_id"]):
                        return  # it takes no more records: who reads it is told so (``view``)
                async with study_writes(self.app_state, self.workspace_id) as db:
                    return await self._append(db, kind, said)
            except Exception:  # noqa: BLE001 - a restart ends the job where no try does
                if wait is None:
                    raise
                logger.warning("the end of the writing was not recorded: trying again")
                await asyncio.sleep(wait)


# ---- what a person reads and answers -----------------------------------------------------------


async def _of_manuscript(
    db: AsyncSession, workspace_id: UUID, key: str, kinds: tuple[str, ...]
) -> list[StudyRecord]:
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind.in_(kinds))
        .order_by(StudyRecord.seq)
    )
    return [r for r in rows if r.payload.get("manuscript") == key]


async def last_of(db: AsyncSession, workspace: Workspace) -> StudyRecord | None:
    """The start of the last manuscript's latest job, or its wait for a journal."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace.id, StudyRecord.kind.in_((service.STARTED, WAITS))
        )
        .order_by(StudyRecord.seq.desc())
    )
    return next((r for r in rows if r.payload["work"] == MANUSCRIPT), None)


async def view(app_state, db: AsyncSession, workspace: Workspace) -> Json | None:
    """The last manuscript: where it stands, the question it waits on and its files, every
    version. None before any."""
    last = await last_of(db, workspace)
    if last is None:
        return None
    key = last.payload["manuscript"]
    rows = await _of_manuscript(
        db, workspace.id, key, (WAITS, ASKED, ANSWERED, FILE, service.DONE, service.FAILED)
    )
    end = next((r for r in rows if r.kind in (service.DONE, service.FAILED)
                and r.payload["job_id"] == last.payload["job_id"]), None)  # fmt: skip
    over = end is None and await run_scope.finished_run(db, workspace.id, last.payload["run_id"])
    host = await host_of(app_state)
    engine = host.manager.by_stage_run.get(key)
    state = None if engine is None else host.manager.state(engine)
    usage = {} if engine is None else host.manager.get(engine).store.record.usage
    problem = "The run was ended before the writing was done" if over else None
    if end is not None and end.kind == service.FAILED:  # a restart says it in its own words
        problem = end.payload.get("message") or end.payload.get("summary")
    code = None if end is None else end.payload.get("code")
    phase = None if state is None else state.phase
    if end is None and not over:
        stands = "waiting" if last.kind == WAITS else "writing"
    elif end is not None and end.kind == service.DONE:
        stands = "written"
    elif code == "PAUSED" and phase == Phase.paused:
        stands = "paused"
    else:
        stands = "stopped" if code == "STOPPED" or phase == Phase.cancelled else "failed"
    answered = {r.payload["gate_id"] for r in rows if r.kind == ANSWERED}
    asked = [r.payload["gate"] for r in rows if r.kind == ASKED]
    waited = next((r for r in rows if r.kind == WAITS), None)
    return {
        "manuscript": key,
        "source": last.payload["source"],
        "studies": last.payload["source"].get("studies"),
        "methods": last.payload.get("methods") or [],
        "state": stands,
        "problem": problem,
        "phase": phase,
        "step": None if state is None else state.step_key,
        "steps": [{"key": s.key, "label": s.label} for s in host.manager.spec.steps],
        "question": next((g for g in reversed(asked) if g["gate_id"] not in answered), None)
        if stands == "writing"
        else None,
        "by": str(last.actor_user_id),
        "asked_at": None if waited is None else waited.created_at,
        "started_at": last.created_at,
        "ended_at": None if end is None else end.created_at,
        "tokens": sum(u.get(k, 0) for u in usage.values()
                      for k in ("input_tokens", "output_tokens")),
        "last_seq": LEAD + (0 if state is None else state.last_source_seq),
        "files": [{**r.payload, "created_at": r.created_at} for r in rows if r.kind == FILE],
    }  # fmt: skip


async def _engine_run(app_state, workspace: Workspace) -> tuple[Host, StudyRecord, str]:
    async with study_reads(app_state, workspace.id) as db:
        last = await last_of(db, workspace)
    host = await host_of(app_state)
    if last is not None and last.kind == WAITS:
        raise APIError(409, "JOURNAL_NEEDED", "Choose the journal the paper is written to first")
    run_id = None if last is None else host.manager.by_stage_run.get(last.payload["manuscript"])
    if last is None or run_id is None:
        raise APIError(404, "NOT_FOUND", "This Workspace has no paper being written")
    return host, last, run_id


async def answer(app_state, workspace: Workspace, user_id: UUID, gate_id: str, body: Json) -> None:
    """The researcher's answer to the question the writing waits on. It is the engine's to refuse:
    a wrong option, or a question already closed."""
    host, last, run_id = await _engine_run(app_state, workspace)
    try:
        given = GateAnswer.model_validate({**body, "actor": "user", "decided_by": str(user_id)})
    except ValidationError as error:
        raise APIError(422, "VALIDATION_ERROR", error.errors()[0]["msg"]) from None
    async with study_reads(app_state, workspace.id) as db:
        await service.still_usable(db, workspace.project_id, last.payload["source"])
    try:
        await host.manager.answer(run_id, gate_id, given)
    except ApiError as error:
        raise APIError(error.status, error.code, error.message) from None
    async with study_writes(app_state, workspace.id) as db:
        await append_record(
            db, workspace.id, kind=ANSWERED, actor_kind="user", actor_user_id=user_id,
            payload={"summary": f"Answered: {given.option_id or given.action}",
                     "manuscript": last.payload["manuscript"], "gate_id": gate_id,
                     "action": given.action, "option_id": given.option_id, "text": given.text},
        )  # fmt: skip
    host.woken(last.payload["manuscript"]).set()


async def pause(app_state, workspace: Workspace) -> None:
    """Pause the writing until the person goes on with it."""
    host, last, run_id = await _engine_run(app_state, workspace)
    key = last.payload["manuscript"]
    host.paused.add(key)
    try:
        await host.manager.pause(run_id)
    except ApiError as error:
        host.paused.discard(key)
        raise APIError(error.status, error.code, error.message) from None
    await _ended(host, last.payload)


async def stop(app_state, workspace: Workspace, user_id: UUID) -> None:
    """End the writing, also while it is paused or waits for its journal."""
    async with study_reads(app_state, workspace.id) as db:
        last = await last_of(db, workspace)
    if last is not None and last.kind == WAITS:
        about = {k: last.payload[k] for k in ("job_id", "run_id", "attempt_id", "manuscript")}
        async with study_writes(app_state, workspace.id) as db:
            await append_record(
                db, workspace.id, kind=service.FAILED, actor_kind="user", actor_user_id=user_id,
                payload={**about, "code": "STOPPED", "message": "it was stopped",
                         "summary": "The writing was stopped."},
            )  # fmt: skip
        return
    host, last, run_id = await _engine_run(app_state, workspace)
    try:
        await host.manager.cancel(run_id)
    except ApiError as error:
        raise APIError(error.status, error.code, error.message) from None
    await _ended(host, last.payload)


async def _ended(host: Host, job: Json) -> None:
    """Let the job that follows the engine say on the record that it ended."""
    host.woken(job["manuscript"]).set()
    if (task := _tasks.get(job["job_id"])) is not None:
        await asyncio.wait({task}, timeout=5)


async def events(app_state, now: Json, after: int, limit: int) -> list[Json]:
    """The events of the manuscript ``now`` (``view``) above ``after``: its journal asked for and
    chosen, then the engine's own, then how it ended when it ended without a paper."""
    key = now["manuscript"]

    def told(seq: int, kind: str, at, payload: Json) -> Json:
        return {"seq": seq, "type": kind, "ts": at, "class": "platform", "payload": payload}

    out = []
    if now["asked_at"] is not None:
        out.append(told(1, "writing.frame_needed", now["asked_at"], {"stage_run_id": key}))
        if journal := now["source"].get("journal"):
            out.append(told(2, "writing.frame_confirmed", now["started_at"], journal))
    host = await host_of(app_state)
    if (run_id := host.manager.by_stage_run.get(key)) is not None:
        for e in host.manager.events(run_id, max(0, after - LEAD), limit):
            body = e.model_dump(mode="json", by_alias=True)
            out.append({"seq": body.pop("source_seq") + LEAD, "ts": body.pop("occurred_at"),
                        **body})  # fmt: skip
    if now["state"] in ("failed", "stopped") and len(out) < limit:
        kind, said = (
            ("stage.status_changed", {"status": "STOPPED"}) if now["state"] == "stopped"
            else ("stage.failed", {"message": now["problem"]})
        )  # fmt: skip
        at = now["ended_at"] or now["started_at"]
        out.append(told(now["last_seq"] + 1, kind, at, said))
    return [{**e, "run_id": key, "stage_key": "writing", "stage_run_id": key}
            for e in out if e["seq"] > after][:limit]  # fmt: skip


async def waiting_of(db: AsyncSession, project_id: UUID, key: str) -> StudyRecord | None:
    """The wait for a journal of the manuscript ``key``, wherever in the project it is."""
    rows = await db.scalars(
        select(StudyRecord)
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(Workspace.project_id == project_id, StudyRecord.kind == WAITS)
        .execution_options(include_all_runs=True)
    )
    return next((r for r in rows if r.payload["manuscript"] == key), None)
