"""What a Workspace holds once its phases are done: the Workspace package.

For every phase: what it is for, what the one who left it wrote of it, what it ran and all it
gathered, as data a front end draws. The same for every kind: the kind gives what its phases ran and
gathered (``WorkspaceKind.results``), the platform adds where each phase stands.

It is read live at any time, with the phases still open shown as they are. When a Run ends
it is kept for good, completed or not: a file with its sha256, and a ``workspace.results`` object in
the Study Record that names it and how the Run ended. A later Run keeps a new version and leaves the
older ones. When it cannot be kept the Study Record says so, and a person can keep it again."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import kinds, objects, phases
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_writes
from management.workspace.run_scope import requested_run, studio_read

logger = logging.getLogger("management.workspace")

SCHEMA = "logos.workspace-results/1"
RESULTS = "workspace.results"
NOT_KEPT = "workspace.results_not_kept"


async def gather(
    app_state, workspace: Workspace, actor: Actor, wait: float | None = None
) -> dict[str, Any]:
    """The package of the Workspace as it stands now. ``gathered`` false: its kind does not give
    the contents of its phases yet, only where they stand. ``working`` true: the overview is being
    made and was not ready within ``wait`` seconds; read again."""
    given = kinds.kind_of(workspace.kind).results
    now = await phases.progress(app_state, workspace, actor)
    found = {} if given is None else await given.gather(app_state, workspace, actor, wait)
    # a copy: what the kind gives may be kept for the next reader
    phase_parts, rest = found.get("phases") or {}, dict(found.get("overview") or {})
    first = rest.pop("first_screen", None)
    said: dict[str, list[str]] = {}
    for s in now["summaries"]:
        said.setdefault(s["phase"], []).append(s["text"])
    return {
        "schema": SCHEMA,
        "workspace": {"id": str(workspace.id), "kind": workspace.kind, "name": workspace.name},
        "gathered": given is not None,
        "working": bool(found.get("working")),
        "first_screen": first,
        "overview": rest or None,
        "phases": [
            {
                "key": p["key"],
                "name": p["name"],
                "value": p["value"],
                "state": p["state"],
                "summaries": said.get(p["key"], []),
                "outputs": p["outputs"],
                **phase_parts.get(p["key"], {"ran": [], "parts": []}),
            }
            for p in now["phases"]
        ],
        "limitations": now["limitations"],
    }


#: keeps under way, held so the event loop does not drop them before they end
_keeping: set[asyncio.Task] = set()


async def keep_later(
    app_state, workspace: Workspace, run_id: str | None, user_id: UUID, ended: str = "completed"
) -> None:
    """``keep`` once the response is sent: making the package may take minutes on a wide table,
    and the Run has already ended. Nothing it meets reaches the caller. ``app_state.keep_inline``
    (tests, on one shared SQLite connection) keeps before returning instead."""

    async def run() -> None:
        try:
            await keep(app_state, workspace, run_id, user_id, ended)
        except Exception:  # noqa: BLE001 - the Run has ended; the log names what failed
            logger.exception("the results of workspace %s were not kept", workspace.id)

    if getattr(app_state, "keep_inline", False):
        await run()
        return
    task = asyncio.create_task(run())
    _keeping.add(task)
    task.add_done_callback(_keeping.discard)


async def drain() -> None:
    """Wait for the keeps under way (shutdown and tests)."""
    if _keeping:
        await asyncio.gather(*list(_keeping), return_exceptions=True)


@contextmanager
def reading(workspace_id: UUID, run_id: str | None):
    """Read the Workspace as the Run ``run_id`` holds it, ended or not; None: as the caller does."""
    if run_id is None:
        yield
        return
    scope = (workspace_id, run_id)
    selected, snapshot = requested_run.set(scope), studio_read.set(scope)
    try:
        yield
    finally:
        studio_read.reset(snapshot)
        requested_run.reset(selected)


@asynccontextmanager
async def _writes(app_state, workspace_id: UUID):
    """Write outside any Run: the one the package is of has ended and takes no more records."""
    selected = requested_run.set(None)
    try:
        async with study_writes(app_state, workspace_id) as db:
            yield db
    finally:
        requested_run.reset(selected)


async def keep(
    app_state, workspace: Workspace, run_id: str | None, user_id: UUID, ended: str = "completed"
) -> bool:
    """Keep the package for good, once the Run is written (``ended``: how; None with no Run when a
    person asks). A failure here never undoes a Run that ended: the Study Record names it, and the
    package stays readable live."""
    if kinds.kind_of(workspace.kind).results is None:
        return False
    try:
        with reading(workspace.id, run_id):
            made = await gather(app_state, workspace, Actor("user", user_id))
            if run_id is not None and ended != "completed":
                made["closing"] = await _closing(app_state, workspace, run_id, user_id, ended)
        content = json.dumps(made, ensure_ascii=False, sort_keys=True, default=str).encode()
        sha256 = hashlib.sha256(content).hexdigest()
        key = f"projects/{workspace.project_id}/workspaces/{workspace.id}/results/{sha256}.json"

        async def chunks():
            yield content

        if not await app_state.file_store.exists(key):
            await app_state.file_store.put(key, chunks())
        async with _writes(app_state, workspace.id) as db:
            held = await db.get(Workspace, workspace.id, with_for_update=True)
            before = await _versions(db, workspace.id)
            await objects.create_object(
                db, held, object_kind=RESULTS, status="committed",
                object_id=before[-1].object_id if before else None,
                data={"schema": SCHEMA, "run_id": run_id, "ended": ended, "storage_key": key,
                      "sha256": sha256, "size_bytes": len(content)},
                actor_kind="user", actor_user_id=user_id,
                summary=f"Kept what the phases of {held.name} ran and gathered.",
            )  # fmt: skip
    except Exception:  # noqa: BLE001 - the Run has ended: nothing here may undo it
        logger.exception("the results of workspace %s were not kept", workspace.id)
        async with _writes(app_state, workspace.id) as db:
            await append_record(
                db, workspace.id, kind=NOT_KEPT, actor_kind="user", actor_user_id=user_id,
                payload={"run_id": run_id, "summary": "The results of this Run could not be kept "
                         "for good. They can still be read now: keep them again."},
            )  # fmt: skip
        return False
    return True


async def _closing(
    app_state, workspace: Workspace, run_id: str, user_id: UUID, ended: str
) -> dict | None:
    """The page the Run ends with; without it the results are kept all the same."""
    from management.workspace import closing, runs

    try:
        # under no lock: gathering what each stage holds takes its own, and Design the shared one
        async with app_state.session_factory() as db:
            run = await runs.run_of(db, workspace.id, run_id)
            page = await closing.page(app_state, db, workspace, run, Actor("user", user_id))
            page["run"]["status"] = ended  # one about to be replaced is kept before it ends
            return page
    except Exception:  # noqa: BLE001 - the page can still be read live
        logger.exception("the closing page of run %s was not kept", run_id)
        return None


async def closing_of(app_state, db: AsyncSession, workspace_id: UUID, run_id: str) -> dict | None:
    """The closing page last kept for the Run; None when none was kept."""
    row = next((r for r in reversed(await _versions(db, workspace_id))
                if r.payload["data"].get("run_id") == run_id), None)  # fmt: skip
    if row is None:
        return None
    return (await read_kept(app_state, db, workspace_id, row.version)).get("closing")


async def _versions(db: AsyncSession, workspace_id: UUID) -> list[StudyRecord]:
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_kind == RESULTS,
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)
    )
    return list(rows)


async def kept(db: AsyncSession, workspace_id: UUID) -> list[dict[str, Any]]:
    """The versions kept, newest first; with a Run selected, its own and those kept by a person."""
    selected = requested_run.get()
    run_id = selected[1] if selected and selected[0] == workspace_id else None
    return [
        {
            "version": r.version,
            "at": r.created_at.isoformat(),
            "ended": r.payload["data"].get("ended", "completed"),
            **{k: r.payload["data"][k] for k in ("run_id", "sha256", "size_bytes")},
        }
        for r in reversed(await _versions(db, workspace_id))
        if not run_id or r.payload["data"]["run_id"] in (None, run_id)
    ]


async def read_kept(app_state, db: AsyncSession, workspace_id: UUID, version: int) -> dict:
    """A version kept, checked against its hash."""
    row = next((r for r in await _versions(db, workspace_id) if r.version == version), None)
    if row is None:
        raise APIError(404, "NOT_FOUND", "This Workspace kept no such version of its results")
    data = row.payload["data"]
    content = b"".join([x async for x in app_state.file_store.open(data["storage_key"])])
    if hashlib.sha256(content).hexdigest() != data["sha256"]:
        raise APIError(409, "PRODUCT_INTEGRITY", "The kept results do not match their hash")
    return json.loads(content)
