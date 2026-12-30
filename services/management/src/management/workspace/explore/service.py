"""An Explore Workspace: the researcher asks a question in plain words of a version the data
Workspace published, and gets a cell whose numbers LOGOS computed itself.

The explorer's model writes the code; the code runs again in the data sandbox on the pinned
table, and the cell is built from that run only: the result, what the code did to the data
(``logos_data.effects``), the reading and the chart (``logos_dataset.answer``). The model reaches
its provider through the gateway on a lease of the Workspace, revoked once the explorer answered.
A failure after the lease is a cell with an ``error_key``, not an exception. No question, row,
code or lease is logged.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Mapping
from typing import Any
from uuid import UUID

import httpx
import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_dataset.answer import answer_chart, read_answer
from logos_dataset.rebuild import table_bytes, table_from_bytes
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.datasets.personal_columns import personal_of, read_with
from management.workspace import objects
from management.workspace.data.jobs import min_cell_of
from management.workspace.data.tables import (
    ParentUnreadable,
    cached_parent,
    rows_now,
)
from management.workspace.data_use import usable
from management.workspace.explore import catalog, issues, rules
from management.workspace.explore.sandbox_run import Rerun, SandboxFailed, rerun
from management.workspace.model_lease import (
    gateway_url,
    lease_for_workspace,
    revoke,
    workspace_usage,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import LOOK as LOOK
from management.workspace.opened import sealed_by
from management.workspace.record import CELL, append_record, study_writes
from management.workspace.sandbox import client_and_options

logger = logging.getLogger("management.workspace.explore")

KIND = "explore"
#: The rows of a result a cell keeps; ``rows_total`` counts them all.
RESULT_ROWS = 500
#: The rows of the parent cell's result the explorer is sent with a follow-up question.
FOLLOWUP_SAMPLE_ROWS = 10
#: The explorer's own name for the result when its answer names none.
DEFAULT_OUTPUT = "result_df"
#: The rows a cell read: the exploration rows of a sealed version, every row once its
#: confirmation part was opened with a reason, every row of a version never sealed, or every row
#: of a sealed version whose part cannot be traced (published before the part was written, or a
#: part that no longer matches its record): read, and said, never refused.
EXPLORATION, ALL_OPENED, ALL_UNSEALED = "exploration", "all_opened", "all_unsealed"
#: On older cells only: a sealed version whose part could not be told was read whole.
UNTRACED = "all_untraced"


def ensure_explore(workspace: Workspace) -> None:
    if workspace.kind != KIND:
        raise APIError(409, "WRONG_WORKSPACE_KIND", "This route is for an explore Workspace")


async def handoff_input(db: AsyncSession, workspace: Workspace, input_id: UUID | None):
    """The pinned ``data.handoff`` the question reads, and its creation record."""
    pinned = []
    for item in await objects.active_inputs(db, workspace.id):
        row = await objects.creation(db, workspace.project_id, item.object_id, item.version)
        if row is not None and row.object_kind == objects.DATA_HANDOFF:
            pinned.append((item, row))
    if input_id is not None:
        for item, row in pinned:
            if item.id == input_id:
                return item, row
        raise APIError(404, "NOT_FOUND", "The input was not found among the pinned handoffs")
    if not pinned:
        raise APIError(409, "EXPLORE_NO_INPUT", "Pin a published version before asking")
    if len(pinned) > 1:
        raise APIError(422, "EXPLORE_INPUT_REQUIRED", "Name the input the question reads")
    return pinned[0]


async def version_table(
    db: AsyncSession, app_state, workspace: Workspace, handed: Mapping[str, Any]
) -> tuple[DatasetVersion, bytes]:
    """The version a handoff names and its table, while it is ``usable``."""
    if not (named := handed.get("dataset_version_id")):
        raise APIError(409, "EXPLORE_TABLE_UNREADABLE", "The handoff names no version")
    version = await usable(db, workspace.project_id, named, "question")
    try:
        return version, await cached_parent(app_state, db, version)
    except ParentUnreadable as error:
        raise APIError(409, "EXPLORE_TABLE_UNREADABLE", str(error)) from None


async def readable(
    db: AsyncSession,
    app_state,
    workspace: Workspace,
    version: DatasetVersion,
    contract: Mapping[str, Any],
    table: bytes,
) -> tuple[bytes, pd.DataFrame, dict[str, Any]]:
    """The rows a question may read (``_part_read``), without the columns of personal data and
    those nobody has spoken of, which ``part`` names (``unread_columns``)."""
    table, frame, part = await _part_read(db, app_state, workspace, version, contract, table)
    personal = await personal_of(db, workspace.project_id, [version])
    if gone := [c for c in frame.columns if str(c) in personal.withheld]:
        frame = frame.drop(columns=gone)
        table = await run_in_threadpool(table_bytes, frame)
        part = {**part, "unread_columns": sorted(personal.unread.intersection(map(str, gone)))}
    return table, frame, part


async def _part_read(
    db: AsyncSession,
    app_state,
    workspace: Workspace,
    version: DatasetVersion,
    contract: Mapping[str, Any],
    table: bytes,
) -> tuple[bytes, pd.DataFrame, dict[str, Any]]:
    """The rows a question may read (``rows_now``) and which they are."""
    frame = await run_in_threadpool(table_from_bytes, table)
    if sealed_by(version, contract) is None:
        return table, frame, {"part": ALL_UNSEALED, "seal_id": None}
    try:
        rows = await rows_now(
            db, app_state.file_store, workspace.project_id, version, contract, frame
        )
    except ParentUnreadable as error:
        raise APIError(409, "EXPLORE_TABLE_UNREADABLE", str(error)) from None
    seal_id = str((version.source_details or {})["seal_part"]["seal_id"])
    if rows is frame:
        return table, frame, {"part": ALL_OPENED, "seal_id": seal_id}
    rows = rows.reset_index(drop=True)
    shown = await run_in_threadpool(table_bytes, rows)
    return shown, rows, {"part": EXPLORATION, "seal_id": seal_id}


async def record_look(
    db: AsyncSession, workspace_id: UUID, user_id: UUID, cell: StudyRecord
) -> None:
    """One look at the data per question asked or run again: what FDR counts when a finding is
    nominated."""
    data = (cell.payload or {}).get("data") or {}
    await append_record(
        db,
        workspace_id,
        kind=LOOK,
        payload={
            "seal_id": data.get("seal_id"),
            "dataset_version_id": data.get("dataset_version_id"),
            "part": data.get("part"),
            "rows_read": data.get("rows_read"),
            "comparisons": 1,
            "cell": cell.object_id,
        },
        actor_kind="user",
        actor_user_id=user_id,
        refs=[objects.ref(CELL, cell.object_id, cell.version)],
    )


async def _parent(db: AsyncSession, workspace: Workspace, cell_id: str) -> dict[str, Any]:
    """The cell a question follows: answered or not (a failed cell is followed with its error)."""
    row = await one_cell(db, workspace, cell_id)
    return (row.payload or {}).get("data") or {}


async def _read_kept(db: AsyncSession, workspace: Workspace, cell_id: str, part: str) -> bool:
    """Whether a cell, or one it came of, read rows a question reading ``part`` may not."""
    following: str | None = cell_id
    while following:
        rows = list(
            await db.scalars(
                select(StudyRecord.payload)
                .where(
                    StudyRecord.workspace_id == workspace.id,
                    StudyRecord.object_kind == CELL,
                    StudyRecord.object_id == following,
                    StudyRecord.kind == "object.committed",
                )
                .order_by(StudyRecord.version)
            )
        )
        made = [payload["data"] for payload in rows]
        parts = {cell.get("part") for cell in made}
        if UNTRACED in parts or (part == EXPLORATION and parts != {EXPLORATION}):
            return True
        following = None if made[-1].get("parent_left_out") else made[-1].get("parent_cell_id")
    return False


def _records(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    return json.loads(frame.head(limit).to_json(orient="records", date_format="iso"))


def _usage(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    return {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in after}


async def _call_explorer(app_state, request: dict[str, Any], token: str):
    """The explorer's answer, or the error key and params of why there is none."""
    settings = app_state.settings
    transport = getattr(app_state, "explorer_transport", None)
    try:
        async with httpx.AsyncClient(
            timeout=settings.explorer_timeout_seconds, transport=transport
        ) as client:
            response = await client.post(
                f"{settings.explorer_url.rstrip('/')}/explore", json=request
            )
        body = response.json() if response.is_success else None
    except httpx.TimeoutException:
        return None, ("error.explorer_timeout", {})
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("explorer call failed: %s", type(exc).__name__)
        return None, ("error.explorer_unreachable", {})
    if not isinstance(body, dict):
        message = f"status {response.status_code}"
        return None, ("error.explorer_failed", {"message": message})
    if body.get("status") != "ok":
        message = str(body.get("message") or "error").replace(token, "[lease]")[:300]
        return None, ("error.explorer_failed", {"message": message})
    return body, None


def _read(
    rerun_: Rerun,
    cell: Mapping[str, Any],
    question: str,
    rows_read: int,
    units: list[str],
    min_cell: int,
) -> dict[str, Any]:
    """What the cell shows of a re-run that gave a result."""
    result = rerun_.result
    intent = cell.get("chart_intent") or None
    reading = read_answer(result, intent, rows_read, rerun_.effects, units, min_cell)
    if small := reading["small"]:  # named, and their values left out of the table and the chart
        count = pd.to_numeric(result[reading["n_column"]], errors="coerce")
        result = result[~(count < min_cell)]
        reading = read_answer(result, intent, rows_read, rerun_.effects, units, min_cell)
        reading |= {"small": small, "flags": [*reading["flags"], "small_left_out"]}
    support = rerun_.effects.get("support") or {}
    if support.get("agrees") is False:
        reading["flags"].append("n_disagrees")
    shown_part = "exploration" if cell.get("part") == EXPLORATION else "all"
    chart, problems = answer_chart(result, reading, intent, question[:80], rows_read, shown_part)
    return {
        "result": {
            "columns": [str(c) for c in result.columns],
            "rows": _records(result, RESULT_ROWS),
            "rows_total": len(result),
        },
        "reading": reading,
        "chart": chart,
        "chart_problems": problems,
    }


async def ask(
    db: AsyncSession,
    app_state,
    workspace: Workspace,
    user_id: UUID,
    question: str,
    input_id: UUID | None = None,
    parent_cell_id: str | None = None,
    missing_values: list[dict[str, Any]] | None = None,
    keep_values: list[dict[str, Any]] | None = None,
) -> StudyRecord:
    """Answer ``question`` and keep the answer as a cell of the Workspace. ``missing_values`` and
    ``keep_values``: values of a column the code must treat as missing, or keep."""
    from management.workspace.data import formulator, names

    ensure_explore(workspace)
    settings = app_state.settings
    if not settings.explorer_url:
        raise APIError(503, "EXPLORER_OFF", "Exploration is not available on this server.")
    try:
        model = await formulator.model(db, app_state, workspace.project_id, user_id)
    except APIError as refused:
        if refused.code != "FORMULATOR_OFF":
            raise
        raise APIError(503, "EXPLORER_OFF", "No model is configured for the Workspaces.") from None
    sandbox = client_and_options(app_state)
    if sandbox is None:
        raise APIError(503, "EXPLORE_SANDBOX_OFF", "No sandbox runs code on this server.")

    item, handoff = await handoff_input(db, workspace, input_id)
    handed = (handoff.payload or {}).get("data") or {}
    contract = handed.get("research_contract") or {}
    version, table = await version_table(db, app_state, workspace, handed)
    await names.read(
        app_state, workspace.project_id, user_id, workspace=workspace, versions=[version.id]
    )
    table, frame, part = await readable(db, app_state, workspace, version, contract, table)
    personal = await personal_of(db, workspace.project_id, [version])
    units = rules.units(contract)
    min_cell = await min_cell_of(app_state, db, handoff.workspace_id)
    parent = None if parent_cell_id is None else await _parent(db, workspace, parent_cell_id)

    workspace_id = workspace.id
    based_on = [objects.ref(objects.DATA_HANDOFF, item.object_id, item.version)]
    refs = [] if parent_cell_id is None else [objects.ref(CELL, parent_cell_id, 1)]
    cell: dict[str, Any] = {
        "status": "ok",
        "question": question,
        "parent_cell_id": parent_cell_id,
        "input_id": str(item.id),
        "dataset_version_id": str(version.id),
        "rows_read": len(frame),
        "table_columns": [str(c) for c in frame.columns],
        **part,
    }
    if parent is not None:
        kept = await _read_kept(db, workspace, parent_cell_id, part["part"])
        if personal.may_go_again(before := parent.get("table_columns")) and not kept:
            cell["table_columns"] = read_with(frame.columns, before)
        else:
            parent, cell["parent_left_out"] = None, True
    asked_with = {
        k: v for k, v in (("missing_values", missing_values), ("keep_values", keep_values)) if v
    }
    if asked_with:
        cell["asked_with"] = asked_with

    before = await workspace_usage(db, workspace_id)
    token = await lease_for_workspace(db, settings, workspace)
    # Release the transaction: the explorer may take minutes.
    await db.commit()
    request: dict[str, Any] = {
        "table": base64.b64encode(table).decode("ascii"),
        "table_name": rules.TABLE_NAME,
        "question": question,
        "gateway_base": gateway_url(settings),
        "lease": token,
        "model": model.model,
        "coding_rules": rules.coding_rules(contract, missing_values or (), keep_values or ()),
        "language_instruction": rules.NAMES,
    }
    if parent is not None and parent.get("dialog"):
        request["dialog"] = parent["dialog"]
        request["sample"] = list((parent.get("result") or {}).get("rows") or [])[
            :FOLLOWUP_SAMPLE_ROWS
        ]
    elif parent is not None:  # a cell that failed: the explorer starts again, told what failed
        request["question"] = (
            f"{question}\n\nThis follows an earlier question that failed: "
            f"{parent.get('question')!r} ({parent.get('error_key') or 'error'})."
        )
    try:
        if frame.columns.empty:  # nothing of the table may be sent
            answer, failed = None, ("error.nothing_to_read", {})
        else:
            answer, failed = await _call_explorer(app_state, request, token)
    finally:
        await revoke(db, token, "explore_done")
        await db.commit()
    cell["usage"] = _usage(before, await workspace_usage(db, workspace_id))
    await formulator.book(app_state, model, cell["usage"])

    if answer is not None:
        output_variable = str(answer.get("output_variable") or DEFAULT_OUTPUT)
        cell.update(
            code=answer.get("code") or "",
            output_variable=output_variable,
            dialog=answer.get("dialog"),
            model_saw=answer.get("model_saw"),
            chart_intent=answer.get("chart") or None,
        )
        if not cell["code"] or not output_variable.isidentifier():
            failed = ("error.no_code", {})
        else:
            failed = await rerun_into(cell, sandbox, table, question, len(frame), units, min_cell)
    if failed is not None:
        cell.update(status="error", error_key=failed[0], error_params=failed[1])

    async with study_writes(app_state, workspace_id) as writes:
        own = await writes.get(Workspace, workspace_id)
        row = await objects.create_object(
            writes,
            own,
            object_kind=CELL,
            data=cell,
            status="committed",
            actor_kind="user",
            actor_user_id=user_id,
            based_on=based_on,
            refs=refs,
        )
        await record_look(writes, workspace_id, user_id, row)
    return row


async def rerun_into(
    cell: dict[str, Any],
    sandbox,
    table: bytes,
    question: str,
    rows_read: int,
    units: list[str],
    min_cell: int,
) -> tuple[str, dict[str, Any]] | None:
    """Run the code again and fill ``cell`` from that run; the error key when it fails."""
    try:
        ran = await rerun(sandbox, table, cell["code"], cell["output_variable"])
    except SandboxFailed as error:
        return "error.sandbox_failed", {"error": error.error}
    except Exception as exc:  # noqa: BLE001 - the sandbox fails many ways; a cell says so
        logger.warning("explore re-run failed: %s", type(exc).__name__)
        return "error.sandbox_failed", {"error": type(exc).__name__}
    cell["effects"] = ran.effects
    if ran.effects.get("status") != "ok" or ran.result is None:
        return "error.code_failed", {"error": str(ran.effects.get("error") or "error")[:300]}
    try:
        shown = await run_in_threadpool(_read, ran, cell, question, rows_read, units, min_cell)
    except Exception as exc:  # noqa: BLE001 - a result the reading cannot take is said so
        logger.warning("explore reading failed: %s", type(exc).__name__)
        return "error.result_unreadable", {"error": type(exc).__name__}
    cell.update(shown)
    return None


def cell_of(row: StudyRecord) -> dict[str, Any]:
    """A cell as the API returns it, before its words are added."""
    data = (row.payload or {}).get("data") or {}
    return {
        "id": row.object_id,
        "version": row.version,
        "created_at": row.created_at.isoformat(),
        **data,
    }


async def presented(db: AsyncSession, workspace: Workspace, rows: list[StudyRecord]) -> list[dict]:
    """The cells with their words, the open data issues that reach each, and the findings its
    version was published with on a column its code reads."""
    sent = await issues.open_issues(db, workspace)
    cells = [cell_of(row) for row in rows]
    found = await issues.version_findings(
        db, [str(c["dataset_version_id"]) for c in cells if c.get("dataset_version_id")]
    )
    out = []
    for cell in cells:
        cell["issues_here"] = issues.reaching(cell, sent)
        cell["findings_here"] = issues.findings_reaching(
            cell, found.get(str(cell.get("dataset_version_id")), [])
        )
        out.append(catalog.present(cell))
    return out


async def _cell_rows(db: AsyncSession, workspace: Workspace) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.object_kind == CELL,
                StudyRecord.kind == "object.committed",
            )
            .order_by(StudyRecord.seq)
        )
    )


async def cells(db: AsyncSession, workspace: Workspace) -> list[StudyRecord]:
    """The newest version of each cell of the Workspace, the newest question first."""
    first: dict[str, int] = {}
    latest: dict[str, StudyRecord] = {}
    for row in await _cell_rows(db, workspace):
        first.setdefault(row.object_id, row.seq)
        latest[row.object_id] = row
    return sorted(latest.values(), key=lambda r: first[r.object_id], reverse=True)


async def one_cell(db: AsyncSession, workspace: Workspace, object_id: str) -> StudyRecord:
    """The newest version of one cell."""
    row = await db.scalar(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace.id,
            StudyRecord.object_kind == CELL,
            StudyRecord.object_id == object_id,
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.version.desc())
        .limit(1)
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", "The cell was not found")
    return row
