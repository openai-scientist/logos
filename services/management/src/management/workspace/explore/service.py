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
from logos_contract.language import DEFAULT_LANGUAGE, code_language_rule
from logos_dataset.answer import answer_chart, read_answer
from logos_dataset.rebuild import table_from_bytes
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.projects.settings_service import effective_section
from management.workspace import objects
from management.workspace.data.lifecycle import HANDOFF
from management.workspace.data.sandbox import client_and_options
from management.workspace.data.tables import ParentUnreadable, cached_parent
from management.workspace.explore import catalog, rules
from management.workspace.explore.sandbox_run import Rerun, SandboxFailed, rerun
from management.workspace.model_lease import (
    gateway_url,
    lease_for_workspace,
    revoke,
    workspace_usage,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import study_writes

logger = logging.getLogger("management.workspace.explore")

KIND = "explore"
CELL = "explore.cell"
#: The rows of a result a cell keeps; ``rows_total`` counts them all.
RESULT_ROWS = 500
#: The rows of the parent cell's result the explorer is sent with a follow-up question.
FOLLOWUP_SAMPLE_ROWS = 10
#: The explorer's own name for the result when its answer names none.
DEFAULT_OUTPUT = "result_df"
#: Every row of the pinned version is read: the chart's subtitle says so.
PART = "all"


def ensure_explore(workspace: Workspace) -> None:
    if workspace.kind != KIND:
        raise APIError(409, "WRONG_WORKSPACE_KIND", "This route is for an explore Workspace")


async def language_of(db: AsyncSession, project_id: UUID) -> str:
    general = await effective_section(db, project_id, "general")
    return str(general.get("language") or DEFAULT_LANGUAGE)


async def _handoff_input(db: AsyncSession, workspace: Workspace, input_id: UUID | None):
    """The pinned ``data.handoff`` the question reads, and its creation record."""
    pinned = []
    for item in await objects.active_inputs(db, workspace.id):
        row = await objects.creation(db, workspace.project_id, item.object_id, item.version)
        if row is not None and row.object_kind == HANDOFF:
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


def _sealed(contract: Mapping[str, Any]) -> bool:
    return any(c.get("kind") == "sealed_part" for c in contract.get("constraints") or [])


async def _parent(db: AsyncSession, workspace: Workspace, cell_id: str) -> dict[str, Any]:
    row = await objects.creation(db, workspace.project_id, cell_id, 1)
    if row is None or row.workspace_id != workspace.id or row.object_kind != CELL:
        raise APIError(404, "NOT_FOUND", "The cell was not found")
    data = (row.payload or {}).get("data") or {}
    if data.get("status") != "ok" or not data.get("dialog"):
        raise APIError(409, "EXPLORE_PARENT_UNANSWERED", "Ask again from an answered cell")
    return data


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
    rerun_: Rerun, answer: Mapping[str, Any], question: str, rows_read: int, units: list[str]
) -> dict[str, Any]:
    """What the cell shows of a re-run that gave a result."""
    result = rerun_.result
    intent = answer.get("chart") or None
    reading = read_answer(result, intent, rows_read, rerun_.effects, units)
    support = rerun_.effects.get("support") or {}
    if support.get("agrees") is False:
        reading["flags"].append("n_disagrees")
    chart, problems = answer_chart(result, reading, intent, question[:80], rows_read, PART)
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
) -> StudyRecord:
    """Answer ``question`` and keep the answer as a cell of the Workspace."""
    from logos_agent.config import AgentConfig, ConfigError

    ensure_explore(workspace)
    settings = app_state.settings
    if not settings.explorer_url or not settings.model_gateway_enabled:
        raise APIError(503, "EXPLORER_OFF", "Exploration is not available on this server.")
    try:
        model = AgentConfig.from_env().model
    except ConfigError:
        raise APIError(503, "EXPLORER_OFF", "No model is configured for the Workspaces.") from None
    sandbox = client_and_options(app_state)
    if sandbox is None:
        raise APIError(503, "EXPLORE_SANDBOX_OFF", "No sandbox runs code on this server.")

    item, handoff = await _handoff_input(db, workspace, input_id)
    handed = (handoff.payload or {}).get("data") or {}
    contract = handed.get("research_contract") or {}
    if _sealed(contract):
        raise APIError(
            409, "EXPLORE_SEALED_VERSION", "This version has a sealed part: it is not explored yet."
        )
    try:
        version = await db.get(DatasetVersion, UUID(str(handed.get("dataset_version_id"))))
        table = await cached_parent(app_state, db, version)
    except (ParentUnreadable, ValueError) as error:
        raise APIError(409, "EXPLORE_TABLE_UNREADABLE", str(error)) from None
    frame = await run_in_threadpool(table_from_bytes, table)
    units = rules.units(contract)
    language = await language_of(db, workspace.project_id)
    parent = None if parent_cell_id is None else await _parent(db, workspace, parent_cell_id)

    workspace_id = workspace.id
    based_on = [objects.ref(HANDOFF, item.object_id, item.version)]
    refs = [] if parent_cell_id is None else [objects.ref(CELL, parent_cell_id, 1)]
    cell: dict[str, Any] = {
        "status": "ok",
        "question": question,
        "parent_cell_id": parent_cell_id,
        "input_id": str(item.id),
        "dataset_version_id": str(version.id),
        "language": language,
    }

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
        "model": model,
        "coding_rules": rules.coding_rules(contract),
        "language_instruction": code_language_rule(language),
    }
    if parent is not None:
        request["dialog"] = parent["dialog"]
        request["sample"] = list((parent.get("result") or {}).get("rows") or [])[
            :FOLLOWUP_SAMPLE_ROWS
        ]
    try:
        answer, failed = await _call_explorer(app_state, request, token)
    finally:
        await revoke(db, token, "explore_done")
        await db.commit()
    cell["usage"] = _usage(before, await workspace_usage(db, workspace_id))

    if answer is not None:
        output_variable = str(answer.get("output_variable") or DEFAULT_OUTPUT)
        cell.update(
            code=answer.get("code") or "",
            output_variable=output_variable,
            dialog=answer.get("dialog"),
            model_saw=answer.get("model_saw"),
        )
        if not cell["code"] or not output_variable.isidentifier():
            failed = ("error.no_code", {})
        else:
            failed = await _rerun_into(cell, sandbox, table, answer, question, len(frame), units)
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
    return row


async def _rerun_into(
    cell: dict[str, Any],
    sandbox,
    table: bytes,
    answer: Mapping[str, Any],
    question: str,
    rows_read: int,
    units: list[str],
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
        shown = await run_in_threadpool(_read, ran, answer, question, rows_read, units)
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


async def presented(db: AsyncSession, project_id: UUID, rows: list[StudyRecord]) -> list[dict]:
    language = await language_of(db, project_id)
    return [catalog.present(cell_of(row), language) for row in rows]


async def cells(db: AsyncSession, workspace: Workspace) -> list[StudyRecord]:
    """The Workspace's cells, newest first."""
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.object_kind == CELL,
                StudyRecord.version == 1,
                StudyRecord.kind == "object.committed",
            )
            .order_by(StudyRecord.seq.desc())
        )
    )


async def one_cell(db: AsyncSession, workspace: Workspace, object_id: str) -> StudyRecord:
    row = await objects.creation(db, workspace.project_id, object_id, 1)
    if row is None or row.workspace_id != workspace.id or row.object_kind != CELL:
        raise APIError(404, "NOT_FOUND", "The cell was not found")
    return row
