"""What an agent needs from whoever runs it, and where its log lives.

``RunContext`` is the host of every engine step. ``StandaloneHost`` hosts an agent outside an
engine run (the oversight PI and Critic, tests). An agent's log is append-only JSONL: one record
per model call, tool call and decision. The loop rebuilds its state from the log, so the log is
at once the checkpoint, the transcript and the eval data (see ``agent.py``).
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .budget import TokenBudget

LOG_SUFFIX = ".log.jsonl"


def safe_key(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def log_name(key: str) -> str:
    """The file name of an agent's log in a step directory."""
    return f"agent-{safe_key(key)}{LOG_SUFFIX}"


@runtime_checkable
class AgentLogStore(Protocol):
    def read(self, key: str) -> list[dict[str, Any]]:
        """Every record of ``key`` in order; a torn last line (a crash mid-write) is dropped."""
        ...

    def append(self, key: str, record: dict[str, Any]) -> None: ...


class DirectoryLogStore:
    """``agent-<key>.log.jsonl`` files in one directory. Each append is flushed and synced, so a
    record that ``append`` returned for survives a crash of the process."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def file(self, key: str) -> Path:
        return self.path / log_name(key)

    def read(self, key: str) -> list[dict[str, Any]]:
        try:
            lines = self.file(key).read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        records: list[dict[str, Any]] = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                break  # a torn line is only ever the last one; nothing after it is trusted
            if isinstance(record, dict):
                records.append(record)
        return records

    def append(self, key: str, record: dict[str, Any]) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":"))
        with self.file(key).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())


class MemoryLogStore:
    """Logs in memory: for tests and for hosts that keep nothing on disk."""

    def __init__(self) -> None:
        self.logs: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def read(self, key: str) -> list[dict[str, Any]]:
        with self._lock:
            return [json.loads(json.dumps(r, default=str)) for r in self.logs.get(key, [])]

    def append(self, key: str, record: dict[str, Any]) -> None:
        with self._lock:
            self.logs.setdefault(key, []).append(json.loads(json.dumps(record, default=str)))


class AgentHost(Protocol):
    """What ``run_agent`` uses from its caller. ``RunContext`` provides all of it.

    ``emit`` and ``checkpoint`` may raise ``RunInterrupted``; the loop defers one raised by an
    emit to its next safe point, so no finished work is lost. ``ask_async`` and ``asks_used``
    are needed only by an agent with ``ask_user=True``."""

    engine_key: str
    budget: TokenBudget
    usage: Any  # add(role, in, out, cached=0, *, to=None); assume(role, tokens, bound, *, to=None)

    def llm_tools(self, role: str) -> Any: ...

    def emit(
        self, activity_type: str, payload: dict[str, Any], summary: str | None = None
    ) -> None: ...

    def checkpoint(self) -> None: ...

    def agent_logs(self) -> AgentLogStore | None: ...


class StandaloneHost:
    """An agent host outside an engine run.

    ``usage_role`` charges every call to that role of ``usage`` (the oversight meter counts by
    actor, not by model role). ``emit`` and ``checkpoint`` default to no-ops; ``logs`` defaults to
    none, so nothing survives the process."""

    def __init__(
        self,
        llm: Any,
        *,
        budget: TokenBudget,
        usage: Any,
        usage_role: str | None = None,
        engine_key: str = "agent",
        logs: AgentLogStore | None = None,
        emit: Callable[[str, dict[str, Any], str | None], None] | None = None,
        checkpoint: Callable[[], None] | None = None,
    ):
        self.engine_key = engine_key
        self.budget = budget
        self.usage = usage if usage_role is None else _RoleUsage(usage, usage_role)
        self.asks_used = 0
        self._llm = llm
        self._logs = logs
        self._emit = emit
        self._checkpoint = checkpoint

    def llm_tools(self, role: str) -> Any:
        return self._llm

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        if self._emit is not None:
            self._emit(activity_type, payload, summary)

    def checkpoint(self) -> None:
        if self._checkpoint is not None:
            self._checkpoint()

    def agent_logs(self) -> AgentLogStore | None:
        return self._logs


class _RoleUsage:
    """A usage meter seen through one fixed role."""

    def __init__(self, usage: Any, role: str):
        self._usage = usage
        self._role = role

    def add(
        self, role: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0, *, to=None
    ) -> None:
        self._usage.add(self._role, input_tokens, output_tokens, cached_tokens, to=to)

    def assume(self, role: str, tokens: int, bound: str, *, to=None) -> None:
        assume = getattr(self._usage, "assume", None)
        if assume is not None:
            assume(self._role, tokens, bound, to=to)
        else:
            self._usage.add(self._role, tokens, 0, to=to)
