"""The re-run of an explorer's code: one session of the data sandbox (Docker, network off) per
question, created for it and deleted after, as a code step of a data Workspace runs
(``workspace.data.code``).

The session holds the pinned table as parquet, the code and the source of ``logos_data.effects``,
and runs one command that executes the code statement by statement on the table and writes the
result and what the code did to the data. The numbers of a cell come from this run only, never
from the explorer's answer. A failure comes back as the name of its error, never as what the code
printed.
"""

from __future__ import annotations

import inspect
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import logos_data.effects
import pandas as pd

from management.workspace.notebook import CODE_SECONDS
from management.workspace.sandbox import opened

TABLE, CODE, SCRIPT = "table.parquet", "code.py", "effects.py"
RESULT, EFFECTS = "result.parquet", "effects.json"


class SandboxFailed(RuntimeError):
    """The sandbox could not run the command or give its files back; ``error`` names why."""

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


@dataclass
class Rerun:
    effects: dict[str, Any]
    result: pd.DataFrame | None


def _error_name(stderr: bytes | str | None) -> str:
    """The name of the error the command raised (``KeyError``), never its message."""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    lines = (stderr or "").strip().splitlines()
    name = (lines[-1] if lines else "").split(":", 1)[0].strip()
    return name if name.isidentifier() else "error"


def command(output_variable: str) -> str:
    return f"python3 {SCRIPT} {TABLE} {CODE} {output_variable} {RESULT} {EFFECTS}"


async def rerun(found, table: bytes, code: str, output_variable: str) -> Rerun:
    """Run ``code`` again on ``table`` in the sandbox ``found`` (``client_and_options``)."""
    files = {
        TABLE: table,
        CODE: code.encode("utf-8"),
        SCRIPT: inspect.getsource(logos_data.effects).encode("utf-8"),
    }
    async with opened(found, files) as session:
        done = await session.exec(command(output_variable), timeout=CODE_SECONDS)
        if done.exit_code != 0:
            raise SandboxFailed(_error_name(done.stderr))
        effects = json.loads((await session.read(Path(EFFECTS))).read())
        result = None
        if effects.get("status") == "ok":
            data = (await session.read(Path(RESULT))).read()
            result = pd.read_parquet(io.BytesIO(data))
        return Rerun(effects=effects, result=result)
