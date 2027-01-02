"""The runner of a cleaning step the agent wrote as code: one session of the data sandbox (Docker,
network off) per run, created for it and deleted after.

The core calls the runner synchronously from the thread a Workspace's work runs in
(``logos_dataset.steps.code_runner``); the runner hands the session's work back to the event loop
the work was started from and waits for it. The session holds the table without the outcome, its
index the row key, as parquet, the code, the parts and a script that applies ``step(df)`` to the
table and to each part in one run and writes each result as parquet. Only the results come back,
read in the worker thread; a failure comes back as the name of its error, never as what the code
printed.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from logos_dataset.steps import UNAVAILABLE, CodeRunner, StepRefused, code_runner

from management.workspace.notebook import CODE_SECONDS
from management.workspace.sandbox import client_and_options, opened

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


async def _run(found, files: dict[str, bytes], results: int) -> list[bytes]:
    async with opened(found, files) as session:
        done = await session.exec(f"python3 {SCRIPT}", timeout=CODE_SECONDS)
        if done.exit_code != 0:
            raise StepRefused(
                "code_failed",
                f"the code failed: exit code {done.exit_code}, {_error_name(done.stderr)}",
            )
        return [(await session.read(Path(f"out{i}.parquet"))).read() for i in range(results)]


def runner(app_state, loop: asyncio.AbstractEventLoop) -> CodeRunner:
    """The runner the core calls from a worker thread, bound to ``loop``. Its ``image``: the id of
    the image its last run was in, None before one."""

    def run(table: pd.DataFrame, code: str, parts: list[list[int]]) -> list[pd.DataFrame]:

        found = client_and_options(app_state)
        if found is None:
            raise StepRefused(
                UNAVAILABLE, "no sandbox: a step written as code runs only in the sandbox"
            )
        run.image = getattr(found[1], "image", None)
        files = {
            TABLE: _parquet(table),
            CODE: code.encode("utf-8"),
            PARTS: json.dumps(parts).encode(),
            SCRIPT: RUN.encode(),
        }
        future = asyncio.run_coroutine_threadsafe(_run(found, files, 1 + len(parts)), loop)
        return [pd.read_parquet(io.BytesIO(d)) for d in future.result(CODE_SECONDS + 60)]

    run.image = None
    return run


@contextmanager
def sandboxed(app_state) -> Iterator[Any]:
    """Inside the block, entered on the event loop, the threads it starts run a step written as
    code in the sandbox: every build of a table from a recipe goes in one, since the result of an
    earlier run (``steps._cache``) may be gone. Never build on the loop itself: the runner waits
    for it."""
    run = runner(app_state, asyncio.get_running_loop())
    with code_runner(run):
        yield run
