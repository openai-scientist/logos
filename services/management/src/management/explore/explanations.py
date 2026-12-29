"""In-process detailed explanation jobs."""

import asyncio
import json
from uuid import UUID

import httpx
from pydantic import BaseModel

from management.explore.models import ProjectExploreStep
from management.workspace.data import formulator

running: dict[UUID, asyncio.Task] = {}


class Live:
    """The explanation a job is writing, as the model writes it, for readers to follow."""

    def __init__(self) -> None:
        self.text = ""
        self.done = False
        self._changed = asyncio.Event()

    def _notify(self) -> None:
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    def add(self, piece: str | None) -> None:
        self.text = "" if piece is None else self.text + piece
        self._notify()

    def finish(self) -> None:
        self.done = True
        self._notify()

    async def follow(self, keepalive: float = 15):
        """The text written so far, then each change (the whole text again after a restart),
        until the job ends; None when nothing changed for ``keepalive`` seconds."""
        sent = 0
        while True:
            changed = self._changed
            if len(self.text) < sent:
                sent = 0
                yield {"reset": True}
            if len(self.text) > sent:
                yield {"text": self.text[sent:]}
                sent = len(self.text)
            if self.done:
                return
            try:
                await asyncio.wait_for(changed.wait(), keepalive)
            except TimeoutError:
                yield None


#: The explanations being written now, by step.
live: dict[UUID, Live] = {}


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


async def _written(client, url, request, writing: Live, spent: dict) -> dict:
    """The explorer's explanation, its text handed to ``writing`` as the model writes it; the
    tokens it took go to ``spent``."""
    async with client.stream("POST", url, json={**request, "stream": True}) as response:
        response.raise_for_status()
        if "ndjson" not in response.headers.get("content-type", ""):
            await response.aread()
            answer = response.json()
            spent.update(answer.get("usage") or {})
            return answer
        async for line in response.aiter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "text":
                text = str(event.get("text") or "").replace(request["lease"], "")
                writing.add(None if event.get("reset") else text)
            elif event.get("event") == "result":
                spent.update(event["data"].get("usage") or {})
                return event["data"]
            elif event.get("event") == "error":
                spent.update(event.get("usage") or {})
                raise ValueError("The explanation could not be written")
    raise ValueError("The explanation stream ended early")


async def run(state, step_id, request, model):
    detail = None
    spent: dict = {}
    writing = live.setdefault(step_id, Live())
    try:
        async with httpx.AsyncClient(
            timeout=state.settings.explorer_timeout_seconds,
            transport=getattr(state, "explorer_transport", None),
        ) as client:
            url = f"{state.settings.explorer_url.rstrip('/')}/explain"
            body = await _written(client, url, request, writing, spent)
            detail = Detail.model_validate(body["explanation_detail"]).model_dump(mode="json")
            detail = _clean(detail, request["lease"])
    except Exception:  # noqa: BLE001 - keep the answer and do not expose credentials
        detail = None
    finally:
        try:
            await formulator.book(state, model, spent)
            async with state.session_factory() as db:
                step = await db.get(ProjectExploreStep, step_id)
                if step is not None:
                    step.explanation_detail = detail
                    step.explanation_status = "ready" if detail is not None else "failed"
                    await db.commit()
        finally:
            running.pop(step_id, None)
            writing.finish()
            if live.get(step_id) is writing:
                live.pop(step_id, None)


def start(state, step, model):
    live[step.id] = Live()
    running[step.id] = asyncio.create_task(run(state, step.id, payload(step, model), model))
