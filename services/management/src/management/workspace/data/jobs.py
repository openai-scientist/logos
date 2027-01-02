"""Work of a data Workspace, in this process.

An operation reads the Workspace's core record from the Study Record, runs the core in a thread
and writes what the core appended, holding the Workspace's lock so two operations never
interleave; a step written as code runs in the sandbox (``code``). Light operations run while
the request waits (``run``); heavy ones (the suite, a
preview, a comparison, a verify) are jobs (``submit``): the route answers with the job's id, and
the job writes ``job.queued`` then ``job.finished`` or ``job.failed`` (with its result) to the
Study Record, which is where its state is read. A job still running when the process stops is
ended as failed when the server starts again (``continuity.JOBS``).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import UUID, uuid4

from logos_data.objects import DatasetVersion as CoreVersion
from logos_data.params import params_of
from logos_dataset.cleaning import CleaningError
from logos_dataset.layers import ReadError
from logos_dataset.rebuild import RebuildError
from logos_dataset.seal import NotSealed, SealBroken, SealError
from logos_dataset.steps import StepRefused
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.heavy import PARQUET, run_heavy
from management.datasets.holdings import SOURCE_PREFIX
from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace import objects
from management.workspace.data import code, lifecycle, told
from management.workspace.data.store import (
    WorkspaceRecord,
    flush,
    load,
    projections_of,
    written,
)
from management.workspace.data.tables import ParentUnreadable, line_table
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.run_scope import (
    data_floor,
    expected_data_floor,
    requested_run,
    studio_read,
)

logger = logging.getLogger("management.workspace.data")

QUEUED, FINISHED, FAILED = "job.queued", "job.finished", "job.failed"
#: Errors whose message the core writes from its own words and counts, never from a cell.
KNOWN = (
    CleaningError,
    StepRefused,
    SealError,
    NotSealed,
    SealBroken,
    ReadError,
    RebuildError,
    KeyError,
)

Work = Callable[[WorkspaceRecord], Any]


#: A table is held by the hash of its bytes: a ``KeyError`` naming one is a table not read.
_TABLE_HASH = re.compile(r"[0-9a-f]{64}")
UNREADABLE = (
    "The data of this run can no longer be read from its original file. "
    "Start a new run on the dataset to work with it again."
)


def _table_missing(error: BaseException) -> bool:
    return (
        isinstance(error, KeyError)
        and bool(error.args)
        and _TABLE_HASH.fullmatch(str(error.args[0])) is not None
    )


def _message(error: BaseException) -> str:
    if _table_missing(error):
        return UNREADABLE
    if isinstance(error, KeyError):
        return f"no column {error.args[0]}" if error.args else "no such column"
    return str(error)


def refusal(error: BaseException) -> APIError:
    """The API's answer to a refusal of the core."""
    if isinstance(error, NotSealed):
        return APIError(409, "NOT_SEALED", _message(error))
    if isinstance(error, StepRefused):
        return APIError(422, "STEP_REFUSED", _message(error), reason=error.reason)
    missing = _table_missing(error)
    return APIError(409, "TABLE_UNREADABLE" if missing else "DATA_REFUSED", _message(error))


@dataclass
class DataJobs:
    tasks: dict[str, asyncio.Task] = field(default_factory=dict)
    locks: dict[UUID, asyncio.Lock] = field(default_factory=dict)

    def _lock(self, workspace_id: UUID) -> asyncio.Lock:
        return self.locks.setdefault(workspace_id, asyncio.Lock())

    async def run(
        self,
        app_state,
        workspace_id: UUID,
        work: Work,
        actor: Actor,
        revision: int | None = None,
        expected_floor: int | None = None,
        size: int | None = 0,
    ) -> Any:
        """``work`` on the Workspace's core record and the steps of its latest Working
        Revision; what it appended is written, and the steps it changed committed as the next
        revision, before this returns. ``revision``: the revision the change starts from, refused
        when it is not the latest. A refusal of the core is raised as is. ``size``: the bytes of
        the table ``work`` computes on, so a large one waits its turn (``run_heavy``): None for
        the table the record holds, 0 for work that only reads the record."""
        from management.workspace.runs import open_run

        async with study_reads(app_state, workspace_id) as db:
            current = await open_run(db, workspace_id)
            floor = await data_floor(db, workspace_id)
        existing = requested_run.get()
        run_token = requested_run.set(
            existing
            if existing and existing[0] == workspace_id
            else (workspace_id, current.id if current else "")
        )
        existing_floor = expected_data_floor.get()
        floor_token = expected_data_floor.set(
            existing_floor
            if existing_floor and existing_floor[0] == workspace_id
            else (workspace_id, floor if expected_floor is None else expected_floor)
        )
        try:
            async with self._lock(workspace_id):
                try:
                    with code.sandboxed(app_state):
                        return await self._run(
                            app_state, workspace_id, work, actor, revision, expected_floor, size
                        )
                except BaseException:
                    # nothing of the operation was written (its writes roll back together): the
                    # kept record goes back to what the Study Record holds
                    projections_of(app_state).rollback(workspace_id)
                    raise
        finally:
            expected_data_floor.reset(floor_token)
            requested_run.reset(run_token)

    async def _run(
        self, app_state, workspace_id, work, actor, revision, expected_floor, size
    ) -> Any:
        from management.workspace.data import service

        async with study_reads(app_state, workspace_id) as db:
            floor = await data_floor(db, workspace_id)
            _ensure_run(floor, expected_floor)
            workspace = await db.get(Workspace, workspace_id)
            latest = await lifecycle.latest_revision(db, workspace)
            if revision is not None:
                lifecycle.ensure_latest(latest, revision)
            record = await load(db, app_state, workspace, locked=True)
            await at_revision(app_state, db, record, latest)
        if size is None:
            size = table_size(record)
        before = self._outcomes(record, latest)
        result = await run_heavy(size, work, record)
        output = None
        if latest is not None and record.opened_from != str(latest.opened_from_version_id):
            # other data was taken in: from this revision on, the line reads that
            latest = replace(
                latest, opened_from_version_id=UUID(record.opened_from), outcome=record.outcome,
                steps=[], inputs=[],
            )  # fmt: skip
        hidden = self._outcomes(record, latest)
        changed = latest is not None and (record.change is not None or hidden != before)
        if not changed and not record.new_lines() and not record.outdated:
            # a read: nothing to write, so no write is opened
            return result
        # Rendering a historical handoff can derive new core objects. Keep the
        # response, but never publish those objects or reuse them on later reads.
        snapshot = studio_read.get()
        if snapshot and snapshot[0] == workspace_id and snapshot == requested_run.get():
            projections_of(app_state).drop(workspace_id)
            return result
        if changed:
            try:
                # a step written as code runs again in the sandbox when the table it gets is
                # new (an outcome declared since it ran)
                async with study_reads(app_state, workspace_id) as db:
                    output = await lifecycle.revision_output(
                        app_state,
                        db,
                        latest.opened_from_version_id,
                        record.steps,
                        hidden,
                        latest.inputs,
                    )
            except StepRefused:
                if record.change is not None:
                    raise
                output = None  # the declaration stands; the table is computed on publishing
            if record.change is None:
                # an outcome declared: the steps are kept from it, so the table may differ
                if output == latest.output_sha256:
                    changed = False
                else:
                    new = [o for o in hidden if o not in before]
                    record.change = "khai outcome " + ", ".join(new)
        shown = await self._cards(app_state, workspace_id, record, size)
        async with study_writes(app_state, workspace_id) as db:
            _ensure_run(await data_floor(db, workspace_id), floor)
            workspace = await db.get(Workspace, workspace_id)
            await flush(db, workspace, record, actor)
            if changed:
                made = lifecycle.Revision(
                    **{**vars(latest), "steps": record.steps, "output_sha256": output}
                )
                committed = await lifecycle.commit_revision(
                    db, workspace, latest, made, actor, record.change
                )
                await _stale_on_columns(db, workspace, latest, committed, record)
            await service.mark_outdated(db, workspace, record)
            await written(db, app_state, workspace_id, record)
            for card in shown:
                await told.show(db, workspace_id, card, actor.user_id)
        return result

    @staticmethod
    async def _cards(app_state, workspace_id, record, size) -> list[dict[str, Any]]:
        """The cards this operation makes due. One that cannot be made is left out, with what it
        wrote: the operation stands without it."""
        async with study_reads(app_state, workspace_id) as db:
            given = await told.held(
                db, workspace_id, UUID(record.opened_from) if record.opened_from else None
            )
        start = len(record.lines)
        try:
            return await run_heavy(size, lambda r: told.due(r, workspace_id, given), record)
        except Exception as error:  # the message may quote data: only its type is kept
            logger.warning("no card for the researcher: %s", type(error).__name__)
            record.back_to(start)
            return []

    @staticmethod
    def _outcomes(record: WorkspaceRecord, latest: lifecycle.Revision | None) -> list[str]:
        """Every outcome the revision's steps are kept from, as the record holds it now."""
        if latest is None:
            return []
        items = list(record.items())
        return lifecycle.outcomes_of(items, latest.opened_from_version_id, latest.outcome)

    async def submit(
        self, app_state, workspace_id: UUID, kind: str, work: Work, actor: Actor,
        size: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:  # fmt: skip
        """Queue ``work``. ``size``: as for ``run``, given for a table the record does not hold yet.
        ``extra``: what its first record says beside the job."""
        from management.workspace.runs import open_run

        job_id = str(uuid4())
        async with study_writes(app_state, workspace_id) as db:
            await db.scalar(
                select(Workspace.id).where(Workspace.id == workspace_id).with_for_update()
            )
            floor = await data_floor(db, workspace_id)
            current = await open_run(db, workspace_id)
            run_id = current.id if current else ""
            await _job_record(db, workspace_id, QUEUED, job_id, kind, actor, extra or {})
        task = asyncio.create_task(
            self._job(app_state, workspace_id, job_id, kind, work, actor, floor, run_id, size)
        )
        self.tasks[job_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(job_id, None))
        return job_id

    async def _job(
        self, app_state, workspace_id, job_id, kind, work, actor, floor, run_id, size
    ) -> None:
        run_token = requested_run.set((workspace_id, run_id))
        floor_token = expected_data_floor.set((workspace_id, floor))
        try:
            await self._finish_job(app_state, workspace_id, job_id, kind, work, actor, floor, size)
        except APIError as error:
            if error.code != "RUN_MISMATCH":
                raise
        finally:
            expected_data_floor.reset(floor_token)
            requested_run.reset(run_token)

    async def _finish_job(
        self, app_state, workspace_id, job_id, kind, work, actor, floor, size
    ) -> None:
        # ``stopped_by``: a rule of the data core or of the platform refused the work
        # (``refusal``), or the work broke (``error``); a job runs in this process, so it has no
        # exit code of its own: a command it ran in the sandbox keeps its own on its run
        try:
            result = await self.run(
                app_state, workspace_id, work, actor, expected_floor=floor, size=size
            )
            state, extra = FINISHED, {"result": result}
        except KNOWN as error:
            state, extra = FAILED, {"error": _message(error), "stopped_by": "refusal"}
        except APIError as error:
            state, extra = FAILED, {"error": error.message, "stopped_by": "refusal",
                                    "code": error.code}  # fmt: skip
        except Exception as error:  # the message may quote data: only its type is kept
            logger.warning("data job failed: %s", type(error).__name__)
            state, extra = FAILED, {"error": type(error).__name__, "stopped_by": "error"}
        async with study_writes(app_state, workspace_id) as db:
            if await data_floor(db, workspace_id) == floor:
                await _job_record(db, workspace_id, state, job_id, kind, actor, extra)

    async def settle(self) -> None:
        """Wait for every job running in this process (tests)."""
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)


def table_size(record: WorkspaceRecord) -> int:
    """The size of the largest table the record holds, as ``run_heavy`` counts it."""
    held = [*record.raws.values(), record.parent_table or b""]
    return max(len(t) * (PARQUET if t.startswith(b"PAR1") else 1) for t in held)


def _ensure_run(current: int, expected: int | None) -> None:
    if expected is not None and current != expected:
        raise APIError(409, "DATA_RUN_CHANGED", "The data run changed while this work was running")


SUMMARIES = {QUEUED: "queued", FINISHED: "finished", FAILED: "failed"}


def _job_summary(kind: str, state: str, extra: dict[str, Any]) -> str:
    """Human-readable summary for Study Record job events: counts and names only, never cell
    values."""
    if state == FAILED:
        err = extra.get("error")
        return f"Job {kind} failed: {err}." if err else f"Job {kind}: failed."
    if state != FINISHED:
        return f"Job {kind}: {SUMMARIES[state]}."
    result = extra.get("result")
    if not isinstance(result, dict):
        return f"Job {kind}: finished."

    if kind == "checks":
        name = result.get("dataset_name")
        findings = result.get("findings")
        affected = result.get("affected_columns")
        by_check = result.get("by_check")
        outcome = result.get("outcome")
        rerun = bool(result.get("rerun"))
        verb = "Re-ran checks" if rerun else "Checked"
        subject = f"{verb} {name}" if name else (f"{verb}" if rerun else "Checks finished")
        if outcome:
            subject += f" (outcome: {outcome})"
        if isinstance(findings, int):
            if findings == 0:
                return f"{subject}: all clear."
            noun = "finding" if findings == 1 else "findings"
            col_part = (
                f" across {affected} {'column' if affected == 1 else 'columns'}"
                if isinstance(affected, int) and affected > 0
                else ""
            )
            top = ""
            if isinstance(by_check, dict) and by_check:
                parts = [
                    f"{str(k).replace('_', ' ')} ({v})"
                    for k, v in list(by_check.items())[:3]
                    if isinstance(v, int) and v > 0
                ]
                if parts:
                    top = f" — {', '.join(parts)}"
            return f"{subject}: {findings} {noun}{col_part}{top}."

    if kind == "seal":
        seal_obj = result.get("seal")
        findings = result.get("findings")
        if isinstance(seal_obj, dict):
            method = seal_obj.get("method")
            frac = seal_obj.get("fraction")
            if method == "none":
                base = "No holdout sealed (exploratory study)"
            elif isinstance(frac, (int, float)) and frac > 0:
                base = f"Sealed {round(frac * 100)}% holdout ({str(method).replace('_', ' ')})"
            else:
                base = f"Seal applied ({str(method or 'holdout').replace('_', ' ')})"
            if isinstance(findings, int):
                noun = "finding" if findings == 1 else "findings"
                return f"{base} · {findings} {noun}."
            return f"{base}."

    if kind == "verify":
        label = result.get("label")
        if isinstance(label, str) and label.strip():
            return f"Verification finished: {label.strip()}."

    return f"Job {kind}: finished."


async def _job_record(db, workspace_id, state, job_id, kind, actor: Actor, extra) -> None:
    await append_record(
        db,
        workspace_id,
        kind=state,
        payload={
            "summary": _job_summary(kind, state, extra),
            "job_id": job_id,
            "job": kind,
            **extra,
        },
        actor_kind=actor.kind,
        actor_user_id=actor.user_id,
        actor_label=actor.label,
    )


async def job_state(db: AsyncSession, workspace_id: UUID, job_id: str) -> dict[str, Any] | None:
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > await data_floor(db, workspace_id),
            StudyRecord.kind.like("job.%"),
        )
        .order_by(StudyRecord.seq.asc())
    )
    mine = [r for r in rows if (r.payload or {}).get("job_id") == job_id]
    if not mine:
        return None
    last = mine[-1].payload
    status = {QUEUED: "queued", FINISHED: "finished", FAILED: "failed"}[mine[-1].kind]
    return {
        "id": job_id,
        "kind": last.get("job"),
        "status": status,
        "result": last.get("result"),
        "error": last.get("error"),
    }


def jobs_of(app_state) -> DataJobs:
    jobs = getattr(app_state, "workspace_data_jobs", None)
    if jobs is None:
        jobs = app_state.workspace_data_jobs = DataJobs()
    return jobs


def held(app_state) -> set[str]:
    """The jobs on the data this process runs, by id."""
    return set(jobs_of(app_state).tasks)


async def mine_at(
    app_state, workspace_id, version: str, method: str, columns, actor: Actor
) -> tuple[dict, list[str]]:
    """Mine the exploration rows of data version ``version`` of this Workspace with its own
    methods, for a Workspace downstream: what it found and the lines the run and its looks wrote,
    which the caller keeps in its own record. Nothing is written here. A step taken since does
    not reach these rows; refused when the Workspace took in other data."""
    from logos_agent import Refused

    from management.workspace.data import service

    def compute(r):
        def made():
            start = len(r.lines)
            return service.mine(r, method, columns, at=version), list(r.lines[start:])

        return r.read(made)

    try:
        return await jobs_of(app_state).run(app_state, workspace_id, compute, actor)
    except KNOWN as error:
        raise Refused(str(error)) from error


async def rows_at(
    app_state, workspace_id, version: str, columns: list[str], comparisons: int, actor: Actor
) -> dict[str, Any]:
    """The exploration rows of data version ``version`` after its recipe, in their order, with
    ``columns`` and the outcome, for code a Workspace downstream writes: the table, the outcome,
    its class counted as positive, the words its output may name, and the lines of the look this
    read is, which the caller keeps in its own record. Nothing is written here. A step
    taken since does not reach these rows. Refused when the Workspace took in other data, or
    before a seal sets the confirmation rows apart."""
    from logos_agent import Refused

    from management.workspace.data import service

    def compute(r):
        def made():
            start = len(r.lines)
            return {
                **service.exploration_rows(r, columns, comparisons, at=version),
                "lines": list(r.lines[start:]),
            }

        return r.read(made)

    try:
        return await jobs_of(app_state).run(app_state, workspace_id, compute, actor)
    except KNOWN as error:
        raise Refused(str(error)) from error


async def min_cell_of(app_state, db: AsyncSession, workspace_id: UUID) -> int:
    """The fewest rows a figure of this data Workspace may rest on: its record's own rule, which
    binds every table, chart and run made from its rows, in this Workspace and downstream."""
    workspace = await db.get(Workspace, workspace_id)
    if workspace is None:
        raise APIError(404, "NOT_FOUND", "The data Workspace was not found")
    return params_of(await load(db, app_state, workspace)).min_cell


async def readiness_level(app_state, workspace, actor: Actor) -> str | None:
    """The level the Workspace's clean version reaches, as its handoff says; None while it has
    no data version or its handoff cannot be made yet: what a Workspace downstream reads."""
    from logos_data.objects import DatasetVersion

    from management.workspace.data import service

    def level(record) -> str | None:
        if not any(True for _ in record.items(DatasetVersion)):
            return None
        return service.handoff(record)["readiness"]["level"]

    try:
        return await jobs_of(app_state).run(app_state, workspace.id, level, actor)
    except KNOWN:
        return None


async def at_revision(app_state, db: AsyncSession, record, latest) -> None:
    """The record read at revision ``latest``: its steps, the version it was opened from, its
    outcome and purpose, and the parent's table when the core holds no layer 1 of it yet."""
    if latest is None:
        return
    record.steps = [dict(s) for s in latest.steps]
    record.opened_from = str(latest.opened_from_version_id)
    record.outcome = latest.outcome
    record.purpose = latest.purpose
    source = f"{SOURCE_PREFIX}{record.opened_from}"
    if not any(v.source.partition("#")[0] == source for v in record.items(CoreVersion)):
        try:
            record.parent_table = await line_table(
                app_state,
                db,
                await db.get(PlatformVersion, latest.opened_from_version_id),
                latest.inputs,
            )
        except ParentUnreadable:
            record.parent_table = None


async def _stale_on_columns(db, workspace, latest, committed, record: WorkspaceRecord) -> None:
    """A change of the steps makes stale only the patterns and features on the columns those
    steps touch, or all of them when a step changes the rows or the outcome; what rests on other
    columns stands."""
    from logos_dataset.explore import EVERY_COLUMN, changed_columns, resting_on

    from management.workspace.data import service

    touched = changed_columns(latest.steps, record.steps or [])
    if not touched:
        return
    try:
        ids = resting_on(service.exploration(record), touched)
    except CleaningError:
        return  # no table loaded: nothing explored on it
    if ids:
        cause = objects.ref(lifecycle.RECIPE, committed.object_id, committed.number)
        why = (
            "a cleaning step that changes the rows or the outcome changed"
            if EVERY_COLUMN in touched
            else f"a cleaning step on {', '.join(sorted(touched))} changed"
        )
        await service._stale_in(db, workspace, cause, ids, why)
