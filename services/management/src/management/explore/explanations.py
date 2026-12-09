"""In-process detailed explanation jobs."""

import asyncio
from uuid import UUID

import httpx
from pydantic import BaseModel

from management.explore.models import ProjectExploreStep

running: dict[UUID, asyncio.Task] = {}


class Method(BaseModel):
    title: str
    detail: str
    formula: str | None
    code_lines: tuple[int, int] | None


class Detail(BaseModel):
    language: str
    result: str
    method: list[Method]
    why: str
    meaning: str
    caveats: list[str]


def _clean(value, lease):
    if isinstance(value, str):
        return value.replace(lease, "") if lease else value
    if isinstance(value, list):
        return [_clean(item, lease) for item in value]
    if isinstance(value, dict):
        return {key: _clean(item, lease) for key, item in value.items()}
    return value


def payload(step, model):
    return {
        "question": step.question,
        "code": step.code or "",
        "refined_goal": step.refined_goal,
        "rows": (step.rows or [])[:200],
        "row_count": step.row_count or 0,
        "columns": step.columns or [],
        "facts": {
            "rows_read": step.rows_read,
            "part": step.part,
            "hidden_columns": sorted({c for t in step.tables for c in t.get("hidden_columns", [])}),
            "tables": [{"name": t["name"], "rows": t["rows_read"]} for t in step.tables],
        },
        "gateway_base": model.base_url,
        "lease": model.api_key,
        "model": model.model,
    }


async def run(state, step_id, request):
    detail = None
    try:
        async with httpx.AsyncClient(
            timeout=state.settings.explorer_timeout_seconds,
            transport=getattr(state, "explorer_transport", None),
        ) as client:
            response = await client.post(
                f"{state.settings.explorer_url.rstrip('/')}/explain", json=request
            )
            response.raise_for_status()
            detail = Detail.model_validate(response.json()["explanation_detail"]).model_dump(
                mode="json"
            )
            detail = _clean(detail, request["lease"])
    except Exception:  # noqa: BLE001 - keep the answer and do not expose credentials
        detail = None
    finally:
        try:
            async with state.session_factory() as db:
                step = await db.get(ProjectExploreStep, step_id)
                if step is not None:
                    step.explanation_detail = detail
                    step.explanation_status = "ready" if detail is not None else "failed"
                    await db.commit()
        finally:
            running.pop(step_id, None)


def start(state, step, model):
    running[step.id] = asyncio.create_task(run(state, step.id, payload(step, model)))
