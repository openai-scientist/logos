"""Background report runs, kept in this process and interrupted on restart."""

import asyncio
import base64
import json
from datetime import UTC, datetime
from uuid import UUID

import httpx
from sqlalchemy import update

from management.explore.models import ProjectExploreStep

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
        ],
        "question": question,
        "max_steps": max_steps,
        "gateway_base": model.base_url,
        "lease": model.api_key,
        "model": model.model,
    }


async def run(state, step_id, request):
    charts, progress, report = [], [], None
    status, message = "error", "Report generation failed."
    try:
        async with httpx.AsyncClient(
            timeout=None, transport=getattr(state, "explorer_transport", None)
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
                        elif kind == "final" and event.get("status") == "ok" and report is not None:
                            status, message = "ok", None
                        if kind in ("progress", "chart"):
                            await _save(state.session_factory, step_id, progress=list(progress))
    except asyncio.CancelledError:
        status, message = "cancelled", None
    except Exception:  # noqa: BLE001 - persist a generic error without model credentials
        pass
    finally:
        if report is None and charts:
            report = {"title": request["question"], "summary": "", "blocks": charts}
        try:
            await _save(
                state.session_factory,
                step_id,
                status=status,
                message=message,
                report=report,
                progress=progress,
            )
            if status == "ok":
                from management.explore import titles

                await titles.start_for_step(state, step_id)
        finally:
            running.pop(step_id, None)
