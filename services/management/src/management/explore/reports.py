"""Background report runs, kept in this process and interrupted on restart."""

import asyncio
import base64
import copy
import json
from datetime import UTC, datetime
from uuid import UUID

import httpx
from sqlalchemy import update

from management.explore import data_checks, guard
from management.explore.models import ProjectExploreStep
from management.workspace.data import formulator

running: dict[UUID, asyncio.Task] = {}


async def interrupt_stale(factory):
    async with factory() as db:
        await db.execute(
            update(ProjectExploreStep)
            .where(ProjectExploreStep.status == "running", ProjectExploreStep.kind == "report")
            .values(status="error", message="interrupted")
        )
        await db.execute(
            update(ProjectExploreStep)
            .where(ProjectExploreStep.explanation_status == "pending")
            .values(explanation_status="failed")
        )
        await db.commit()


async def _save(factory, step_id, **values):
    async with factory() as db:
        step = await db.get(ProjectExploreStep, step_id)
        if step is None:
            return
        for key, value in values.items():
            setattr(step, key, value)
        if values.get("status") in ("ok", "error", "cancelled") and step.started_at:
            started = step.started_at
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            step.duration_ms = max(0, int((datetime.now(UTC) - started).total_seconds() * 1000))
        await db.commit()


def payload(model, names, reads, question, max_steps):
    return {
        "tables": [
            {"name": name, "table": base64.b64encode(read.parquet).decode()}
            for name, read in zip(names, reads, strict=True)
            if read.columns
        ],
        "question": question,
        "max_steps": max_steps,
        "gateway_base": model.base_url,
        "lease": model.api_key,
        "model": model.model,
    }


async def run(state, step_id, request, frames, constraints, question, model, note=None):
    spent = None
    charts, progress, report = [], [], None
    status, message = "error", "Report generation failed."
    error_stage = None
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300.0), transport=getattr(state, "explorer_transport", None)
        ) as client:
            async with client.stream(
                "POST", f"{state.settings.explorer_url.rstrip('/')}/analyze", json=request
            ) as response:
                if response.status_code == 409:
                    message = "EXPLORER_BUSY"
                else:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        kind = event.get("type")
                        if kind == "progress":
                            phase = event.get("phase")
                            if phase not in ("explore", "summary", "report", "error"):
                                continue
                            progress.append(
                                {
                                    "at": datetime.now(UTC).isoformat(),
                                    "type": phase,
                                    "label": str(event.get("label") or "")[:300],
                                }
                            )
                        elif kind == "usage":
                            spent = event
                        elif kind == "error":
                            stage = event.get("stage")
                            if stage in {
                                "workspace",
                                "exploration",
                                "chart",
                                "report_generation",
                                "report_assembly",
                            }:
                                error_stage = stage
                        elif kind == "chart":
                            chart = event.get("chart") or {}
                            charts.append(chart)
                            progress.append(
                                {
                                    "at": datetime.now(UTC).isoformat(),
                                    "type": "chart",
                                    "label": f"Chart: {chart.get('title', '')}"[:300],
                                }
                            )
                        elif kind == "report":
                            report = event.get("report")
                            if report is not None:
                                # the engine titles it with all it was told, not only the question
                                report["title"] = question
                        elif kind == "final":
                            if event.get("status") == "ok" and report is not None:
                                status, message = "ok", None
                            else:
                                code = event.get("code")
                                message = (
                                    code
                                    if code
                                    in {
                                        "REPORT_CLARIFICATION_REQUIRED",
                                        "REPORT_EXPLORATION_FAILED",
                                        "REPORT_GENERATION_FAILED",
                                        "REPORT_EMPTY",
                                        "REPORT_EXECUTION_FAILED",
                                    }
                                    else "REPORT_FAILED"
                                )
                        if kind in ("progress", "chart"):
                            await _save(state.session_factory, step_id, progress=list(progress))
    except asyncio.CancelledError:
        status, message = "cancelled", None
    except httpx.TimeoutException:
        status, message = "error", "REPORT_TIMEOUT"
    except Exception:  # noqa: BLE001 - persist a generic error without model credentials
        pass
    finally:
        await formulator.book(state, model, spent)
        checked = data_checks.verify(
            question, frames, data_checks.DataResult(frame=None), constraints
        )
        outcome = (
            "answered"
            if status == "ok"
            else ("cancelled" if status == "cancelled" else "execution_error")
        )
        checked_block = False
        if status == "ok" and report is not None:
            for block in report.get("blocks", []):
                if block.get("type") not in {"chart", "table"}:
                    continue
                evidence = block.get("evidence") or {}
                answer = {
                    "rows": block.get("rows"),
                    "row_count": block.get("row_count") if evidence.get("rows_complete") else None,
                }
                checked_block = True
                block_check = guard.verify(question, frames, answer, constraints)
                block["verification"] = {
                    "status": block_check.status,
                    "reasons": block_check.reasons,
                    "checks": block_check.checks,
                }
                if block_check.status == "blocked":
                    checked = block_check
                    break
        if (
            status == "ok"
            and not checked_block
            and constraints.get("source_mode") == "compare"
            and constraints.get("comparison_column")
        ):
            checked = guard.verify(question, frames, {}, constraints)
        if status == "ok" and checked.status == "blocked":
            status, outcome, message, report = (
                "error",
                "insufficient_evidence",
                "; ".join(checked.reasons)[:300],
                None,
            )
        if status != "ok":
            report = None
        try:
            async with state.session_factory() as db:
                step = await db.get(ProjectExploreStep, step_id)
                if step is not None:
                    tables = copy.deepcopy(step.tables or [])
                    request_identity = {
                        key: tables[0].get("_explore", {}).get(key)
                        for key in (
                            "request_id",
                            "request_fingerprint",
                            "reference_documents",
                            "reference_provenance",
                        )
                        if tables[0].get("_explore", {}).get(key) is not None
                    }
                    guard.store(
                        tables,
                        guard.metadata(
                            checked,
                            tables,
                            outcome=outcome,
                            df_version=(report or {}).get("evidence", {}).get("df_version"),
                        ),
                    )
                    tables[0]["_explore"].update(request_identity)
                    if outcome == "execution_error":
                        tables[0]["_explore"]["error_code"] = (
                            message
                            if message and message.startswith(("REPORT_", "EXPLORER_"))
                            else "REPORT_FAILED"
                        )
                        if error_stage:
                            tables[0]["_explore"]["error_stage"] = error_stage
                    step.tables = tables
                    await db.commit()
            await _save(
                state.session_factory,
                step_id,
                status=status,
                message=note if status == "ok" else message,
                report=report,
                progress=progress,
            )
            if status == "ok":
                from management.explore import titles

                await titles.start_for_step(state, step_id)
        finally:
            running.pop(step_id, None)
