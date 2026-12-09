"""Explorer: one route that runs Data Formulator's DataTransformationAgent on an exploration table.

The model is reached through the Platform model gateway with a short-lived lease. No key is read
from the environment, and nothing sensitive (lease, full question, rows) is logged.
"""

import base64
import hashlib
import io
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from importlib import metadata
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

log = logging.getLogger("explorer")

MAX_ROWS = 200
#: The explanation call: result rows it sees, tokens it may spend, seconds it may take.
EXPLAIN_ROWS = 30
EXPLAIN_TOKENS = 200
EXPLAIN_SECONDS = float(os.environ.get("EXPLORER_EXPLAIN_SECONDS", "20"))
EXPLAIN_MAX_CHARS = 600
TIMEOUT_SECONDS = float(os.environ.get("EXPLORER_TIMEOUT_SECONDS", "120"))

app = FastAPI(title="logos-explorer")
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="explore")
_run_lock = threading.Lock()  # one agent run at a time: a run's sandbox worker is stopped after it


class NamedTable(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    table: list[dict[str, Any]] | str


class ExploreRequest(BaseModel):
    table: list[dict[str, Any]] | str | None = None
    table_name: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    tables: list[NamedTable] | None = Field(default=None, min_length=1, max_length=5)
    question: str = Field(min_length=1)
    gateway_base: str
    lease: str
    model: str
    #: A follow-up: the parent answer's dialog (as this service returned it) and a sample of its
    #: result rows. Data Formulator's follow-up updates the parent's script over the same input
    #: table, so the parent's result table is rebuilt here by that script, not sent.
    dialog: list[dict[str, Any]] | None = None
    data_sample: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def validate_tables(self):
        if self.tables is not None:
            if self.table is not None or self.table_name is not None:
                raise ValueError("Use either tables or table and table_name")
            if len({item.name for item in self.tables}) != len(self.tables):
                raise ValueError("Table names must be unique")
        elif self.table is None or self.table_name is None:
            raise ValueError("table and table_name are required")
        return self

    def inputs(self) -> list[NamedTable]:
        if self.tables is not None:
            return self.tables
        return [NamedTable(name=self.table_name, table=self.table)]


def _frame(table: list[dict[str, Any]] | str) -> pd.DataFrame:
    if isinstance(table, str):
        return pd.read_parquet(io.BytesIO(base64.b64decode(table)))
    return pd.DataFrame.from_records(table)


EXPLAIN_SYSTEM = (
    "You explain the result of a data question to a non-technical reader. You are given the "
    "question, the refined goal, the result's columns and its first rows (not the source data). "
    "Answer in Markdown, in the same language as the question, in this shape: ONE lead sentence "
    "(at most 25 words) that states the main finding, then, only when they add something, at "
    "most 4 short bullets, each on its own line starting with '- ', with the facts that support "
    "it. Never list every row: pick the few that matter (the top, the bottom, a notable gap). "
    "Round the numbers: percentages to 1 decimal, other decimals to 2 significant decimals, "
    "thousands separators on large numbers. Take every number from the rows shown; do not guess "
    "causes, do not mention code, no headings, no tables, no bold. "
    "If the rows shown are only part of the result, say nothing about the rest."
)


def _passes_through(source: pd.DataFrame, row_count: int, columns: list[str]) -> bool:
    """The answer is the source table shown again (as many rows, no new column): nothing to explain."""
    return (
        row_count > 0
        and row_count == len(source)
        and bool(columns)
        and all(str(c) in {str(x) for x in source.columns} for c in columns)
    )


def _tidy(text: str, limit: int) -> str:
    """The text with each line's spaces collapsed and blank lines dropped, cut to ``limit``
    characters at a line (bullet) boundary; a first line longer than that is cut as it is."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    kept: list[str] = []
    for line in (x for x in lines if x):
        if len("\n".join([*kept, line])) > limit:
            break
        kept.append(line)
    return "\n".join(kept) if kept else (lines and next((x for x in lines if x), ""))[:limit]


def _explain(
    client: Any, req: ExploreRequest, refined: dict[str, Any], rows: list[dict]
) -> str | None:
    """One small model call over the question and the first result rows; None on any failure."""
    shown = rows[:EXPLAIN_ROWS]
    if not shown:
        return None
    goal = refined.get("detailed_instruction") or refined.get("display_instruction") or ""
    user = (
        f"Question: {req.question}\n"
        f"Refined goal: {str(goal)[:500]}\n"
        f"Columns: {', '.join(str(c) for c in shown[0])}\n"
        f"Result rows (first {len(shown)} of {len(rows)} returned):\n"
        f"{json.dumps(shown, default=str, ensure_ascii=False)}"
    )
    messages = [
        {"role": "system", "content": EXPLAIN_SYSTEM},
        {"role": "user", "content": user},
    ]
    try:
        response = client.get_completion(
            messages=messages, max_tokens=EXPLAIN_TOKENS, timeout=EXPLAIN_SECONDS, num_retries=0
        )
        text = response.choices[0].message.content
    except Exception as exc:  # noqa: BLE001 - the explanation is optional; the answer stands without it
        log.warning("explanation failed: %s", type(exc).__name__)
        return None
    text = str(text or "")
    if req.lease:
        text = text.replace(req.lease, "")
    return _tidy(text, EXPLAIN_MAX_CHARS) or None


def _error(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message[:300]}


def _remove(root: str) -> None:
    shutil.rmtree(root, ignore_errors=True)
    if os.path.exists(root):
        log.warning("explorer workspace was not removed")


def _release_sandbox_workers() -> None:
    """A warm sandbox worker keeps the request's workspace as its working directory; stop it."""
    from data_formulator.sandbox.local_sandbox import _worker_pool

    with _worker_pool._lock:
        idle = list(_worker_pool._available)
        _worker_pool._available.clear()
        _worker_pool._all[:] = [w for w in _worker_pool._all if w not in idle]
    for proc, conn in idle:
        _worker_pool.discard(proc, conn)
        proc.join(timeout=5)


def _run_agent(req: ExploreRequest, root: str) -> dict[str, Any]:
    from data_formulator.agents.agent_data_transform import DataTransformationAgent
    from data_formulator.agents.client_utils import Client
    from data_formulator.datalake.workspace import Workspace

    with _run_lock:
        explanation = None
        try:
            workspace = Workspace("local:explorer", root_dir=root)
            inputs = req.inputs()
            frames = [_frame(item.table) for item in inputs]
            for item, frame in zip(inputs, frames, strict=True):
                workspace.write_parquet(frame, item.name)
            client = Client("openai", req.model, req.lease, req.gateway_base)
            agent = DataTransformationAgent(client=client, workspace=workspace)
            tables = [{"name": item.name} for item in inputs]
            if req.dialog:
                result = agent.followup(tables, req.dialog, req.data_sample or [], req.question)[0]
            else:
                result = agent.run(tables, req.question)[0]
            if result.get("status") == "ok":
                got = result["content"]
                got_rows = got["rows"][:MAX_ROWS]
                got_columns = list(got_rows[0]) if got_rows else []
                if not any(
                    _passes_through(frame, int(got["virtual"]["row_count"]), got_columns)
                    for frame in frames
                ):
                    explanation = _explain(client, req, result.get("refined_goal") or {}, got_rows)
        finally:
            _release_sandbox_workers()
    if result.get("status") != "ok":
        return _error(str(result.get("content") or "The agent did not produce a result."))
    content = result["content"]
    rows = content["rows"][:MAX_ROWS]
    refined = result.get("refined_goal") or {}
    dialog = json.dumps(result.get("dialog") or [], default=str, sort_keys=True)
    return {
        "status": "ok",
        "code": result.get("code", ""),
        "rows": rows,
        "row_count": int(content["virtual"]["row_count"]),
        "columns": list(rows[0]) if rows else [],
        "chart": refined.get("chart"),
        "refined_goal": refined,
        "dialog": json.loads(dialog),
        "dialog_digest": hashlib.sha256(dialog.encode()).hexdigest(),
        "explanation": explanation,
        "df_version": metadata.version("data_formulator"),
    }


@app.post("/explore")
def explore(req: ExploreRequest) -> dict[str, Any]:
    started = time.monotonic()
    root = tempfile.mkdtemp(prefix="explorer_")
    try:
        future = _pool.submit(_run_agent, req, root)
        try:
            out = future.result(timeout=TIMEOUT_SECONDS)
        except FutureTimeout:
            out = _error("The exploration timed out.")
        except Exception as exc:  # noqa: BLE001 - the agent and gateway fail many ways; reply, not crash
            out = _error(f"{type(exc).__name__}: {exc}")
    finally:
        _remove(root)
    if out["status"] != "ok" and req.lease:
        # a provider's auth error can echo the key it was given: the lease never leaves in a reply
        out["message"] = out["message"].replace(req.lease, "[lease]")
    log.info(
        "explore status=%s question_chars=%d row_count=%s seconds=%.2f",
        out["status"],
        len(req.question),
        out.get("row_count"),
        time.monotonic() - started,
    )
    return out
