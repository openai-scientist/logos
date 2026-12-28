"""Move an Explore Workspace to the newer version the data Workspace published, and run the code of
its cells again on it, without the model.

The pin moves to the newest version of the handoff; each cell that read the old one gets a new
version: the same question and code, the result, effects and reading of the new table, and how they
changed. The answer may stay the same while what the code had to handle changed (a code of a
missing value the data Workspace now leaves empty): the effects say so.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.personal_columns import read_with
from management.workspace import objects
from management.workspace.data.jobs import min_cell_of
from management.workspace.explore import rules, service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import CELL, study_writes
from management.workspace.sandbox import client_and_options

#: The most cells one move runs again, the newest questions first; the others are listed skipped.
MAX_REPLAYED = 50


def effect_totals(cell: Mapping[str, Any]) -> dict[tuple[str, str], int]:
    """How many rows each kind of effect touched, per column."""
    totals: dict[tuple[str, str], int] = {}
    for effect in (cell.get("effects") or {}).get("effects") or []:
        kind = str(effect.get("kind"))
        if kind == "rows_dropped":
            marked = [m["column"] for m in effect.get("marks") or []]
            column, count = ",".join(marked) or str(effect.get("frame")), effect.get("dropped")
        elif kind == "cells_blanked":
            column, count = str(effect.get("source") or effect.get("column")), effect.get("count")
        else:
            continue
        totals[(kind, column)] = totals.get((kind, column), 0) + int(count or 0)
    return totals


def diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """What changed between two versions of a cell: the answer, the rows read, the effects."""
    then, now = effect_totals(before), effect_totals(after)
    changes = [
        {"kind": kind, "column": column, "before": then.get(key, 0), "after": now.get(key, 0)}
        for key in sorted(set(then) | set(now))
        for kind, column in [key]
        if then.get(key, 0) != now.get(key, 0)
    ]

    def rows(cell):
        return json.dumps((cell.get("result") or {}).get("rows"), sort_keys=True, default=str)

    return {
        "answer_changed": before.get("status") != after.get("status")
        or rows(before) != rows(after),
        "rows_read": [before.get("rows_read"), after.get("rows_read")],
        "effects_change": changes,
        "data_changed": bool(changes),
    }


async def advance(
    db: AsyncSession, app_state, workspace: Workspace, user_id: UUID, input_id: UUID
) -> dict[str, Any]:
    """Pin the newest version of the input's handoff in place of the old one and run each cell
    that read the old one again on the new table."""
    service.ensure_explore(workspace)
    sandbox = client_and_options(app_state)
    if sandbox is None:
        raise APIError(503, "EXPLORE_SANDBOX_OFF", "No sandbox runs code on this server.")
    item, _ = await service.handoff_input(db, workspace, input_id)
    newest = await objects.latest_version(db, workspace.project_id, item.object_id)
    if newest is None or newest <= item.version:
        raise APIError(409, "EXPLORE_INPUT_CURRENT", "The input is the newest version handed on")
    handoff = await objects.creation(db, workspace.project_id, item.object_id, newest)
    if handoff is None or handoff.object_kind != objects.DATA_HANDOFF:
        raise APIError(409, "EXPLORE_INPUT_CURRENT", "The newer version is not a handoff")
    handed = (handoff.payload or {}).get("data") or {}
    contract = handed.get("research_contract") or {}
    version, table = await service.version_table(db, app_state, workspace, handed)
    table, frame, part = await service.readable(db, app_state, workspace, version, contract, table)
    units = rules.units(contract)
    min_cell = await min_cell_of(app_state, db, handoff.workspace_id)

    old = [
        row
        for row in await service.cells(db, workspace)
        if ((row.payload or {}).get("data") or {}).get("input_id") == str(item.id)
    ]
    chosen, skipped = old[:MAX_REPLAYED], [r.object_id for r in old[MAX_REPLAYED:]]
    remade: list[tuple[StudyRecord, dict[str, Any]]] = []
    for row in chosen:
        before = (row.payload or {}).get("data") or {}
        cell = {
            k: before.get(k)
            for k in (
                "question", "parent_cell_id", "code", "output_variable", "dialog", "model_saw",
                "chart_intent", "asked_with",
            )
            if before.get(k) is not None
        }  # fmt: skip
        cell.update(
            status="ok",
            dataset_version_id=str(version.id),
            rows_read=len(frame),
            # the dialog came of the table read then, the result of this one
            table_columns=read_with(frame.columns, before.get("table_columns")),
            **part,
            replayed_from={
                "version": row.version,
                "dataset_version_id": before.get("dataset_version_id"),
            },
        )
        if before.get("code") and str(before.get("output_variable") or "").isidentifier():
            failed = await service.rerun_into(
                cell, sandbox, table, str(before.get("question") or ""), len(frame), units,
                min_cell,
            )  # fmt: skip
        else:
            failed = ("error.no_code", {})
        if failed is not None:
            cell.update(status="error", error_key=failed[0], error_params=failed[1])
        cell["diff"] = diff(before, cell)
        remade.append((row, cell))

    # Release the read transaction before the writes of the Study Record.
    await db.commit()
    async with study_writes(app_state, workspace.id) as writes:
        own = await writes.get(Workspace, workspace.id)
        pinned = await objects.pin_input(
            writes, own, actor_user_id=user_id, object_id=item.object_id, version=newest
        )
        await objects.unpin_input(writes, own, item.id, actor_user_id=user_id)
        rows = []
        for row, cell in remade:
            cell["input_id"] = str(pinned.id)
            rows.append(
                await objects.create_object(
                    writes,
                    own,
                    object_kind=CELL,
                    object_id=row.object_id,
                    data=cell,
                    status="committed",
                    actor_kind="user",
                    actor_user_id=user_id,
                    based_on=[objects.ref(objects.DATA_HANDOFF, item.object_id, newest)],
                    refs=[objects.ref(CELL, row.object_id, row.version)],
                )
            )
            await service.record_look(writes, own.id, user_id, rows[-1])
        pinned_id = pinned.id
    return {"input_id": str(pinned_id), "version": newest, "rows": rows, "skipped": skipped}
