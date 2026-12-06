"""A summary of one agent's session, built from its log: turns, tools, tokens, compactions, how
it stopped and how long it took. A stage publishes it as an output; nothing else keeps it."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ToolStats(BaseModel):
    calls: int = 0
    errors: int = 0


class AgentTrace(BaseModel):
    agent: str = ""
    turns: int = 0
    tools: dict[str, ToolStats] = {}
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: None when no reply reported its cached tokens: unknown is not zero.
    cached_tokens: int | None = None
    #: The tokens the model calls of the session were charged, summaries of compactions included.
    charged_tokens: int = 0
    compactions: int = 0
    compaction_tokens: int = 0
    #: Summaries that failed; the session went on without folding.
    compaction_failures: int = 0
    resumes: int = 0
    #: ``None`` when the session has no end record (it is paused or was cut).
    stopped: str | None = None
    reason: str = ""
    model_ms: int = 0
    tools_ms: int = 0
    wall_ms: int | None = None


def build_trace(records: list[dict[str, Any]]) -> AgentTrace:
    """The trace of the last run of an agent's log (``logs.read(key)``): its records from the
    last ``invoke_agent`` on, resumes included."""
    starts = [i for i, r in enumerate(records) if r.get("op") == "invoke_agent"]
    segment = records[starts[-1] :] if starts else records
    trace = AgentTrace()
    for record in segment:
        match record.get("op"):
            case "invoke_agent":
                trace.agent = record.get("agent", "")
            case "chat":
                usage = record.get("usage") or {}
                trace.turns += 1
                trace.prompt_tokens += usage.get("prompt") or 0
                trace.completion_tokens += usage.get("completion") or 0
                if usage.get("cached") is not None:
                    trace.cached_tokens = (trace.cached_tokens or 0) + usage["cached"]
                trace.charged_tokens += record.get("charged", 0)
                trace.model_ms += record.get("latency_ms", 0)
            case "call_failed":
                trace.charged_tokens += record.get("charged", 0)
            case "tool":
                stats = trace.tools.setdefault(record["tool"], ToolStats())
                stats.calls += 1
                stats.errors += 0 if record.get("ok") else 1
                trace.tools_ms += record.get("latency_ms", 0)
            case "compact":
                trace.compactions += 1
                trace.compaction_tokens += record.get("charged", 0)
                trace.charged_tokens += record.get("charged", 0)
            case "compact_failed":
                trace.compaction_failures += 1
                trace.compaction_tokens += record.get("charged", 0)
                trace.charged_tokens += record.get("charged", 0)
            case "resume":
                trace.resumes += 1
            case "done":
                trace.stopped, trace.reason = record.get("stopped"), record.get("reason", "")
                trace.wall_ms = (record.get("metrics") or {}).get("wall_ms")
    return trace


def trace_of(host: Any, key: str) -> AgentTrace | None:
    """The trace of the agent logged under ``key`` on ``host``; None when the host keeps no log or
    holds none for the key."""
    logs = host.agent_logs() if callable(getattr(host, "agent_logs", None)) else None
    records = logs.read(key) if logs is not None else []
    return build_trace(records) if records else None
