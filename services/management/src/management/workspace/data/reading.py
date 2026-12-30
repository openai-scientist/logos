"""How the platform reads the results of a data Workspace: its core record in its queue, then the
analyses of its table outside it, so nobody waits for them."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict
from dataclasses import astuple
from typing import Any

from logos_dataset import notebook, review_pack
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace.data import critic, dossier, files, lifecycle, results
from management.workspace.data.jobs import jobs_of
from management.workspace.exposure import personal_now
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, record_item, study_reads


async def _taken(
    app_state, workspace: Workspace, actor: Actor, withheld: bool = False
) -> results.Taken | None:
    async with study_reads(app_state, workspace.id) as db:
        found = await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace.id)
            .order_by(StudyRecord.seq)
        )
        rows = [record_item(r) for r in found]
        critique = await critic.latest(db, workspace)
        personal = await personal_now(db, workspace) if withheld else None
    key = _state_of(workspace, rows, [critique, personal and [*map(sorted, astuple(personal))]])
    if key in _READ:
        _READ.move_to_end(key)
        return _READ[key][0]
    kept = results.of_rows(rows, critique)
    taken = await jobs_of(app_state).run(
        app_state, workspace.id, lambda r: results.take(r, withhold=withheld, **kept), actor
    )
    _READ[key] = (taken, None)
    while len(_READ) > _READ_MOST:
        _READ.popitem(last=False)
    return taken


#: what was read of a record and made of it, by the state of the record: the results and a file
#: of them read while nothing new is recorded are made once (a wide table takes minutes)
_READ: OrderedDict[str, tuple[Any, dict[str, Any] | None]] = OrderedDict()
_READ_MOST = 2


def _state_of(workspace: Workspace, rows: list[dict[str, Any]], critique: Any) -> str:
    """Every item of the record as it stands (a status can change in place), the critique and
    what is kept from the models."""
    said = [(r["id"], r["seq"], r["status"], r["version"]) for r in rows]
    text = json.dumps([str(workspace.id), said, critique], default=str, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


async def _finished(taken: Any) -> dict[str, Any]:
    """``results.finish`` of ``taken``, once for each state of the record. ``_READ`` is read and
    written here, on the loop, never on the thread that finishes: ``_taken`` reorders it."""
    key = next((k for k, (t, _) in _READ.items() if t is taken), None)
    if key is not None and _READ[key][1] is not None:
        return _apart(_READ[key][1])
    made = await asyncio.to_thread(results.finish, taken)
    if key is not None and key in _READ and _READ[key][0] is taken:
        _READ[key] = (taken, made)
    return _apart(made)


def _apart(made: dict[str, Any]) -> dict[str, Any]:
    """The kept results as a new dict, its overview too: a reader that takes a part out of what it
    is given (``first_screen``) leaves the kept one whole for the next."""
    overview = made.get("overview")
    return {**made, **({"overview": dict(overview)} if isinstance(overview, dict) else {})}


#: the analyses being made, by the table they read: two readers of one table wait for the same
_MAKING: dict[str, asyncio.Task] = {}


async def gathered(
    app_state,
    workspace: Workspace,
    actor: Actor,
    wait: float | None = None,
    withheld: bool = False,
) -> dict[str, Any]:
    """What each phase ran and gathered, and what it adds up to; empty before a version is read.
    The analyses of a wide table take minutes: after ``wait`` seconds the phases are given alone,
    ``working`` true, and the analyses go on for the next reader. ``withheld``: for the assistant,
    without the columns of personal data; the person reads them all."""
    taken = await _taken(app_state, workspace, actor, withheld)
    if taken is None:
        return {}
    if taken.tables is None:
        return await _finished(taken)
    key = results.key_of(taken.tables)
    task = _MAKING.get(key)
    if task is None:
        task = asyncio.create_task(asyncio.to_thread(results.analyses_of, taken.tables))
        _MAKING[key] = task
        task.add_done_callback(lambda _: _MAKING.pop(key, None))
    done, _ = await asyncio.wait({task}, timeout=wait)
    if not done:
        return {"phases": taken.phases, "working": True}
    task.result()
    return await _finished(taken)


async def analysed(
    app_state, workspace: Workspace, actor: Actor, key: str, outcome: str | None = None
) -> dict | None:
    taken = await _taken(app_state, workspace, actor)
    if taken is None or taken.tables is None:
        return None
    return await asyncio.to_thread(results.one_analysis, taken.tables, key, outcome)


async def filed(
    app_state, workspace: Workspace, actor: Actor, name: str, made: dict[str, Any]
) -> bytes | None:
    taken = await _taken(app_state, workspace, actor)
    if taken is None or name not in files.LIST:
        return None
    written = {}
    if name in (*files.WRITTEN, "package.zip"):
        written = await _written(app_state, workspace)
    held = taken.held
    return await asyncio.to_thread(files.file, name, made, held.cleaned, held.read, written)


async def _written(app_state, workspace: Workspace) -> dict[str, bytes]:
    """The notebook and the Methods paragraph of the latest recipe; none when the raw file can no
    longer be read."""
    async with app_state.session_factory() as db:
        revision = await lifecycle.latest_revision(db, workspace)
        if revision is None:
            return {}
        try:
            study, records = await dossier.study(app_state, db, workspace, revision)
        except APIError:
            return {}
    return {
        "notebook.ipynb": json.dumps(notebook.build(study), ensure_ascii=False, indent=1).encode(),
        "methods.md": review_pack.methods_text(study, records).encode(),
    }
