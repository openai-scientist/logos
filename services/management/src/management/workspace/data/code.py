"""The runner of a cleaning step the agent wrote as code: one session of the data sandbox (Docker,
network off) per run, created for it and deleted after.

The core calls the runner synchronously from the thread a Workspace's work runs in
(``logos_dataset.steps.code_runner``); the runner hands the session's work back to the event loop
the work was started from and waits for it. The session holds the table without the outcome, its
index the row key, as parquet, the code, the parts and a script that applies ``step(df)`` to the
table and to each part in one run and writes each result as parquet. Only the results come back;
a failure comes back as the name of its error, never as what the code printed.
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pandas as pd
from agents.sandbox import Manifest
from agents.sandbox.entries import File
from logos_dataset.steps import UNAVAILABLE, CodeRunner, StepRefused

TIMEOUT_SECONDS = 300
TABLE, CODE, PARTS, SCRIPT = "table.parquet", "step.py", "parts.json", "run_step.py"
RUN = """\
import json
import pandas as pd

space = {}
exec(compile(open("step.py").read(), "step.py", "exec"), space)
step = space["step"]
table = pd.read_parquet("table.parquet")
parts = json.load(open("parts.json"))
outs = [step(table.copy())] + [step(table.loc[part].copy()) for part in parts]
for i, out in enumerate(outs):
    if not isinstance(out, pd.DataFrame):
        raise TypeError("step(df) returned no DataFrame")
    out.to_parquet(f"out{i}.parquet")
print(json.dumps({"results": len(outs)}))
"""


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    try:
        frame.to_parquet(buffer)
    except Exception as error:  # the message may quote a cell: only its type is kept
        raise StepRefused(
            "code_table", f"the table cannot go to the sandbox ({type(error).__name__})"
        ) from error
    return buffer.getvalue()


def _error_name(stderr: bytes) -> str:
    """The name of the error the code raised (``KeyError``), never its message."""
    lines = stderr.decode("utf-8", "replace").strip().splitlines()
    last = lines[-1] if lines else ""
    name = last.split(":", 1)[0].strip()
    return name if name.isidentifier() else "error"


async def _run(found, table: pd.DataFrame, code: str, parts: list[list[int]]) -> list[pd.DataFrame]:
    client, options = found
    entries = {
        TABLE: File(content=_parquet(table)),
        CODE: File(content=code.encode("utf-8")),
        PARTS: File(content=json.dumps(parts).encode()),
        SCRIPT: File(content=RUN.encode()),
    }
    session = await client.create(manifest=Manifest(entries=entries), options=options)
    from management.workspace.data.sandbox import registry  # it imports this module

    held = registry()
    container = getattr(getattr(session, "state", None), "container_id", None)
    if container:
        held.opened(str(container))
    try:
        async with session:
            done = await session.exec(f"python3 {SCRIPT}", timeout=TIMEOUT_SECONDS)
            if done.exit_code != 0:
                raise StepRefused(
                    "code_failed",
                    f"the code failed: exit code {done.exit_code}, {_error_name(done.stderr)}",
                )
            outs = []
            for i in range(1 + len(parts)):
                data = await session.read(Path(f"out{i}.parquet"))
                outs.append(pd.read_parquet(io.BytesIO(data.read())))
            return outs
    finally:
        try:
            await client.delete(session)
            if container:
                held.closed(str(container))
        except Exception:  # noqa: BLE001 - left behind, the next start reaps it from the list
            pass


def runner(app_state, loop: asyncio.AbstractEventLoop) -> CodeRunner:
    """The runner the core calls from a worker thread, bound to ``loop``."""

    def run(table: pd.DataFrame, code: str, parts: list[list[int]]) -> list[pd.DataFrame]:
        from management.workspace.data.sandbox import client_and_options

        found = client_and_options(app_state)
        if found is None:
            raise StepRefused(
                UNAVAILABLE, "no sandbox: a step written as code runs only in the sandbox"
            )
        future = asyncio.run_coroutine_threadsafe(_run(found, table, code, parts), loop)
        return future.result(TIMEOUT_SECONDS + 60)

    return run
