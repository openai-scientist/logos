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
import re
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
from pydantic import BaseModel, Field

log = logging.getLogger("explorer")

MAX_ROWS = 200
TIMEOUT_SECONDS = float(os.environ.get("EXPLORER_TIMEOUT_SECONDS", "120"))

app = FastAPI(title="logos-explorer")
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="explore")
_run_lock = threading.Lock()  # one agent run at a time: a run's sandbox worker is stopped after it


class ExploreRequest(BaseModel):
    table: list[dict[str, Any]] | str = Field(
        description="Exploration rows as JSON records, or a base64 parquet file."
    )
    table_name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    question: str = Field(min_length=1)
    gateway_base: str
    lease: str
    model: str
    coding_rules: str = ""
    language_instruction: str = ""
    dialog: list[Any] | None = None
    sample: list[dict[str, Any]] = Field(default_factory=list)


_SAMPLE_ROWS = re.compile(r"Sample Data \(first (\d+) rows\)")
FOLLOWUP_SAMPLE_ROWS = 10


def _frame(table: list[dict[str, Any]] | str) -> pd.DataFrame:
    if isinstance(table, str):
        return pd.read_parquet(io.BytesIO(base64.b64decode(table)))
    return pd.DataFrame.from_records(table)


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


def _measured(client: Any, seen: list[dict[str, int]]) -> Any:
    """Wrap the client's completion call to record how large each prompt was and how many sample
    rows it carried."""
    original = client.get_completion

    def counted(*args: Any, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or (args[0] if args else [])
        text = "\n".join(str(m.get("content")) for m in messages if isinstance(m, dict))
        found = _SAMPLE_ROWS.search(text)
        seen.append({"prompt_chars": len(text), "sample_rows": int(found.group(1)) if found else 0})
        return original(*args, **kwargs)

    client.get_completion = counted
    return client


def _run_agent(req: ExploreRequest, root: str) -> dict[str, Any]:
    from data_formulator.agents.agent_data_transform import DataTransformationAgent
    from data_formulator.agents.client_utils import Client
    from data_formulator.datalake.workspace import Workspace

    seen: list[dict[str, int]] = []
    with _run_lock:
        try:
            workspace = Workspace("local:explorer", root_dir=root)
            workspace.write_parquet(_frame(req.table), req.table_name)
            client = _measured(Client("openai", req.model, req.lease, req.gateway_base), seen)
            agent = DataTransformationAgent(
                client=client,
                workspace=workspace,
                agent_coding_rules=req.coding_rules,
                language_instruction=req.language_instruction,
            )
            tables = [{"name": req.table_name}]
            if req.dialog:
                sample = req.sample[:FOLLOWUP_SAMPLE_ROWS]
                result = agent.followup(tables, req.dialog, sample, req.question)[0]
            else:
                result = agent.run(tables, req.question)[0]
        finally:
            _release_sandbox_workers()
    if result.get("status") != "ok":
        return _error(str(result.get("content") or "The agent did not produce a result."))
    content = result["content"]
    rows = content["rows"][:MAX_ROWS]
    refined = result.get("refined_goal") or {}
    dialog = result.get("dialog") or []
    digest = json.dumps(dialog, default=str, sort_keys=True)
    return {
        "status": "ok",
        "code": result.get("code", ""),
        "rows": rows,
        "row_count": int(content["virtual"]["row_count"]),
        "columns": list(rows[0]) if rows else [],
        "chart": refined.get("chart"),
        "refined_goal": refined,
        "dialog": dialog,
        "dialog_digest": hashlib.sha256(digest.encode()).hexdigest(),
        "output_variable": refined.get("output_variable"),
        "model_saw": {
            "calls": len(seen),
            "sample_rows": max((c["sample_rows"] for c in seen), default=0),
            "prompt_chars": sum(c["prompt_chars"] for c in seen),
        },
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
