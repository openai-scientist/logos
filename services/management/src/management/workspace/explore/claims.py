"""What an Explore Workspace claims: never "confirmed".

Opening the confirmation part of a sealed version is allowed, with a reason of the researcher's
own, and recorded for good: every later cell on it says it read every row, and so does every
nomination made from those cells. Nothing is blocked; what was done is written down, and the
strictness falls on the claim.

A nomination hands one finding, with the cells behind it, to a question Workspace (Hypothesis)
through a link of the Study: a Run of this Workspace makes it, a manager approves the link and a
member accepts it, as every link does. It carries how many looks this Workspace took at the
same content (each question asked, each cell run again), the Benjamini-Hochberg correction of the
p values a cell's result holds over a family of at least that many tests, and the state of the
confirmation part. Its claim level is "exploratory".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from logos_data.fdr import benjamini_hochberg
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.workspace import links, objects, runs
from management.workspace.explore import service
from management.workspace.explore.catalog import present
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import EXPLORED, may_be_read, reads_of, rows_opened
from management.workspace.record import CELL, append_record
from management.workspace.run_scope import requested_run

NOMINATION = "explore.nomination"
#: The names a result column of p values goes by (the coding rules ask for ``p_value``; a model
#: may still prefix it with the test, as ``chi_square_p_value``).
P_COLUMNS = ("p", "p_value", "pvalue", "p.value")
P_SUFFIXES = ("_p_value", "_pvalue")
CONFIRMATION = {
    service.EXPLORATION: "sealed",
    service.ALL_OPENED: "opened",
    service.ALL_UNSEALED: "unsealed",
    service.UNTRACED: "untraced",
}


async def open_confirmation(
    db: AsyncSession, workspace: Workspace, user_id: UUID, input_id: UUID, reason: str
) -> dict[str, Any]:
    """Record that this Workspace reads every row of a sealed input from now on, and why."""
    service.ensure_explore(workspace)
    reason = reason.strip()
    if not reason:
        raise APIError(422, "REASON_REQUIRED", "Say why the confirmation part is opened")
    item, handoff = await service.handoff_input(db, workspace, input_id)
    handed = (handoff.payload or {}).get("data") or {}
    version = await db.get(
        DatasetVersion,
        UUID(str(handed.get("dataset_version_id"))),
        with_for_update=True,
        populate_existing=True,
    )
    recorded = ((version.source_details or {}) if version is not None else {}).get("seal_part")
    if not recorded:
        raise APIError(409, "EXPLORE_NOT_SEALED", "This version has no sealed part to open")
    seal_id = str(recorded["seal_id"])
    opened = await rows_opened(db, workspace.project_id, seal_id)
    if opened is not None and opened.same_split and opened.recorded:
        read = await may_be_read(db, workspace.project_id, seal_id)
        raise APIError(409, "ALREADY_OPENED", "This confirmation part is already open" + (
            "" if read else " for the final check of a study: it can be read here once the result "
            "of that check is read"))  # fmt: skip
    row = await append_record(
        db,
        workspace.id,
        kind=EXPLORED,
        payload={
            "seal_id": seal_id,
            "dataset_version_id": str(version.id),
            "input_id": str(item.id),
            "reason": reason,
        },
        actor_kind="user",
        actor_user_id=user_id,
        refs=[objects.ref(handoff.object_kind, item.object_id, item.version)],
    )
    return {"seal_id": seal_id, "dataset_version_id": str(version.id), "seq": row.seq}


async def looks(db: AsyncSession, workspace: Workspace, cell: Mapping[str, Any]) -> int:
    """The looks this Workspace took at the content ``cell`` read: the same seal, or the same
    version when it has none. At least one."""
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace.id, StudyRecord.kind == service.LOOK
        )
    )
    seal_id = cell.get("seal_id")
    key, value = (
        ("seal_id", seal_id) if seal_id else ("dataset_version_id", cell.get("dataset_version_id"))
    )
    counted = sum(
        int((r.payload or {}).get("comparisons") or 1)
        for r in rows
        if (r.payload or {}).get(key) == value
    )
    return max(1, counted)


def _p_values(cell: Mapping[str, Any]) -> tuple[str | None, list[float]]:
    result = cell.get("result") or {}
    column = next(
        (
            c
            for c in result.get("columns") or []
            if str(c).lower() in P_COLUMNS or str(c).lower().endswith(P_SUFFIXES)
        ),
        None,
    )
    if column is None:
        return None, []
    values = []
    for row in result.get("rows") or []:
        value = row.get(column)
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
            values.append(float(value))
    # one test written on every row of its groups is one test, not one per row
    return column, list(dict.fromkeys(values))


def correction(cell: Mapping[str, Any], m: int) -> dict[str, Any]:
    """The Benjamini-Hochberg adjusted p values of the cell's result over a family of ``m`` tests
    at least (the ones not printed count as p = 1), or "uncorrected" when it holds none."""
    column, p_values = _p_values(cell)
    if not p_values:
        return {"method": None, "m": m, "label": "uncorrected"}
    family = max(m, len(p_values))
    return {
        "method": "benjamini_hochberg",
        "m": family,
        "column": column,
        "p_values": p_values,
        "adjusted": benjamini_hochberg(p_values, family),
        "label": "corrected",
    }


async def nominate(
    db: AsyncSession,
    app_state,
    workspace: Workspace,
    user_id: UUID,
    cell_ids: list[str],
    statement: str,
    target_id: UUID,
    message: str,
) -> dict[str, Any]:
    """Hand a finding and the cells behind it to a question Workspace through a link."""
    service.ensure_explore(workspace)
    target = await db.get(Workspace, target_id)
    if target is None or target.project_id != workspace.project_id:
        raise APIError(404, "NOT_FOUND", "The target Workspace was not found")
    shown = []
    states = set()
    reads = await reads_of(db, workspace.project_id)
    for cell_id in dict.fromkeys(cell_ids):
        row = await service.one_cell(db, workspace, cell_id)
        cell = (row.payload or {}).get("data") or {}
        if cell.get("status") != "ok":
            raise APIError(422, "EXPLORE_CELL_NOT_ANSWERED", "Nominate from answered cells only")
        m = await looks(db, workspace, cell)
        state = CONFIRMATION.get(str(cell.get("part")), "unsealed")
        if state == "sealed" and await rows_opened(
            db, workspace.project_id, cell["seal_id"], reads=reads
        ):
            state = "opened"  # since the cell read its rows
        states.add(state)
        shown.append(
            {
                "ref": objects.ref(CELL, row.object_id, row.version),
                "question": cell.get("question"),
                "code": cell.get("code"),
                "output_variable": cell.get("output_variable"),
                "dataset_version_id": cell.get("dataset_version_id"),
                "summary": (present(cell).get("reading") or {}).get("summary"),
                "part": cell.get("part"),
                "looks": m,
                "correction": correction(cell, m),
            }
        )
    confirmation = next(s for s in ("opened", "untraced", "unsealed", "sealed") if s in states)
    data = {
        "statement": statement.strip(),
        "cells": shown,
        "looks": max(c["looks"] for c in shown),
        "confirmation": confirmation,
        "claim_level": "exploratory",
    }
    run = await runs.start_run(
        db, app_state, workspace, actor_user_id=user_id, title="Nomination",
        purpose="nominate", trigger="user",
    )  # fmt: skip
    # what it makes is this Run's, whatever Run the request named
    token = requested_run.set((workspace.id, str(run.id)))
    try:
        made = await objects.create_object(
            db,
            workspace,
            object_kind=NOMINATION,
            data=data,
            status="committed",
            actor_kind="user",
            actor_user_id=user_id,
            based_on=[c["ref"] for c in shown],
            summary=f"Nomination: {data['statement'][:200]}",
        )
        await runs.finish_run(
            app_state, db, workspace, run.id, status="completed", reason=None, actor_user_id=user_id
        )
        requested_run.set(None)  # the link hands on an ended Run
        link = await links.request_link(
            db, workspace, target, run_id=run.id, items=None, message=message,
            actor_user_id=user_id,
        )  # fmt: skip
    finally:
        requested_run.reset(token)
    return {"object_id": made.object_id, **data, "link_id": link.object_id}
