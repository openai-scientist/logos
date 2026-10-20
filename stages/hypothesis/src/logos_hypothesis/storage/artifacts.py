"""Per-run stage artifacts as ``stage-NN/<file>``; writes are the engine's atomic write."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_engine.store import write_atomic


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def stage_dirname(stage: int) -> str:
    return f"stage-{int(stage):02d}"


def write_json_atomic(path: Path, obj: Any) -> None:
    write_atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


class ArtifactStore:
    """Reads and writes the ``stage-NN`` directories of one run."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)

    # -- paths ------------------------------------------------------------

    def stage_dir(self, stage: int) -> Path:
        return self.run_dir / stage_dirname(stage)

    def path(self, stage: int, relpath: str) -> Path:
        base = self.stage_dir(stage).resolve()
        target = (base / relpath).resolve()
        if base != target and base not in target.parents:
            raise ValueError(f"artifact path escapes the stage directory: {relpath!r}")
        return target

    def exists(self, stage: int, relpath: str) -> bool:
        return self.path(stage, relpath).exists()

    # -- writes -----------------------------------------------------------

    def write_text(self, stage: int, relpath: str, text: str) -> None:
        write_atomic(self.path(stage, relpath), text.encode("utf-8"))

    def write_json(self, stage: int, relpath: str, obj: Any) -> None:
        write_json_atomic(self.path(stage, relpath), obj)

    def write_jsonl(self, stage: int, relpath: str, rows: Iterable[dict[str, Any]]) -> None:
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_atomic(self.path(stage, relpath), body.encode("utf-8"))

    # -- reads ------------------------------------------------------------

    def read_text(self, stage: int, relpath: str) -> str:
        return self.path(stage, relpath).read_text(encoding="utf-8")

    def read_json(self, stage: int, relpath: str) -> Any:
        return json.loads(self.read_text(stage, relpath))

    def read_jsonl(self, stage: int, relpath: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for line in self.read_text(stage, relpath).splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def list_files(self, stage: int) -> list[str]:
        base = self.stage_dir(stage)
        if not base.is_dir():
            return []
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())

    # -- partial results --------------------------------------------------
    # Pieces of a stage's result kept while it runs (a scored batch, a card). They live outside
    # ``stage-NN`` so a paused or retried stage can reuse them, and are keyed by attempt so a new
    # attempt never sees them.

    def partial_dir(self, stage: int, attempt: int) -> Path:
        return self.run_dir / "partial" / stage_dirname(stage) / f"attempt-{attempt}"

    def _partial_path(self, stage: int, attempt: int, name: str) -> Path:
        base = self.partial_dir(stage, attempt).resolve()
        target = (base / name).resolve()
        if target.parent != base:
            raise ValueError(f"partial name must be a plain file name: {name!r}")
        return target

    def write_partial(self, stage: int, attempt: int, name: str, obj: Any) -> None:
        write_json_atomic(self._partial_path(stage, attempt, name), obj)

    def read_partial(self, stage: int, attempt: int, name: str) -> Any | None:
        """The stored piece, or ``None`` when it is missing or unreadable."""
        try:
            return json.loads(self._partial_path(stage, attempt, name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # -- model call log ---------------------------------------------------
    # Every model call of a stage, as sent and as answered, kept outside ``stage-NN`` so a rerun
    # of the stage does not erase how an earlier try reached (or failed to reach) its result.

    def llm_log_dir(self, stage: int, attempt: int) -> Path:
        return self.run_dir / "llm_calls" / stage_dirname(stage) / f"attempt-{attempt}"

    def write_llm_call(self, stage: int, attempt: int, label: str, record: Any) -> str:
        """Store one call record; returns its path relative to the run directory."""
        base = self.llm_log_dir(stage, attempt)
        base.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:60] or "call"
        # Numbered in call order; the count and the write run without an await in between.
        number = sum(1 for _ in base.glob("*.json")) + 1
        target = base / f"{number:04d}-{slug}.json"
        write_json_atomic(target, record)
        return str(target.relative_to(self.run_dir))

    # -- versioning -------------------------------------------------------

    def reset_stage(self, stage: int) -> None:
        shutil.rmtree(self.stage_dir(stage), ignore_errors=True)
        self.stage_dir(stage).mkdir(parents=True, exist_ok=True)

    def restore_archived_stage(self, attempt: int, stage: int) -> bool:
        """Restore the files ``invalidate_from`` archived for ``stage``; False if none."""
        source = self.run_dir / "attempts" / str(attempt) / stage_dirname(stage)
        if not source.is_dir():
            return False
        self.reset_stage(stage)
        shutil.copytree(source, self.stage_dir(stage), dirs_exist_ok=True)
        return True

    def read_archived_json(self, attempt: int, stage: int, relpath: str) -> Any | None:
        """A file that ``invalidate_from`` moved to ``attempts/<attempt>``, or ``None``."""
        try:
            path = self.run_dir / "attempts" / str(attempt) / stage_dirname(stage) / relpath
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
