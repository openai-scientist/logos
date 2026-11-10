"""What the researcher said at a gate, kept beside the run so the step it sends back can read it.

Gate answers reach the engine once; the step that redoes the work runs later and may run again
after a restart, so the answer is stored as a file of the run, never in a step's outputs (a send
back archives those).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_engine import RunContext


class Feedback:
    def __init__(self, runs_root: Path):
        self.root = Path(runs_root)

    def _path(self, ctx: RunContext, gate: str) -> Path:
        return self.root / ctx.run_id / "writing" / f"{gate}.json"

    def save(self, ctx: RunContext, gate: str, value: Any) -> None:
        path = self._path(ctx, gate)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def load(self, ctx: RunContext, gate: str) -> Any:
        path = self._path(ctx, gate)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
