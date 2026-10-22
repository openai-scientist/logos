"""Recorded model replies for tests: replay what ``OpenAIClient(recorder=...)`` captured
(``ReplayLLM``), or the model turns of an agent log (``TranscriptLLM``).

A replay fails when the tools sent now differ in shape from the recorded request, so a changed
tool schema cannot pass on stale replies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..agent import Reply, _reply_of, request_digest
from ..llm import reply_from_body
from ..spec import SpecError


def shape(tools: list[dict], tool_choice: Any) -> dict:
    """Tool names, each tool's sorted ``properties`` keys and ``required``, and the tool_choice."""
    described = []
    for tool in tools:
        function = tool.get("function") or {}
        params = function.get("parameters") or {}
        described.append(
            {
                "name": function.get("name"),
                "properties": sorted(params.get("properties") or {}),
                "required": sorted(params.get("required") or []),
            }
        )
    return {"tools": described, "tool_choice": tool_choice}


def _compare(recorded: dict, now: dict) -> None:
    if recorded["tool_choice"] != now["tool_choice"]:
        raise AssertionError(
            f"tool_choice changed: recorded {recorded['tool_choice']!r}, now {now['tool_choice']!r}"
        )
    old = {t["name"]: t for t in recorded["tools"]}
    new = {t["name"]: t for t in now["tools"]}
    if list(old) != list(new):
        raise AssertionError(f"tool names changed: recorded {list(old)}, now {list(new)}")
    for name, tool in old.items():
        for key in ("properties", "required"):
            if tool[key] != new[name][key]:
                raise AssertionError(
                    f"tool {name!r}: {key} changed: recorded {tool[key]}, now {new[name][key]}"
                )


class ReplayLLM:
    def __init__(self, records: list[dict]):
        # Only answered attempts: errors and retries are not replies.
        self._records = [r for r in records if r.get("status") == 200 and r.get("response")]
        self._next = 0

    @classmethod
    def from_dir(cls, path: Path) -> ReplayLLM:
        """Numbered ``*.json`` files, each one recorder record, in number order."""
        files = sorted(Path(path).glob("*.json"), key=lambda p: (int(p.stem), p.name))
        return cls([json.loads(f.read_text(encoding="utf-8")) for f in files])

    def complete(
        self, messages: list[dict], tools: list[dict], *, tool_choice="required", **_
    ) -> Reply:
        assert self._next < len(self._records), "replay exhausted: more calls than recordings"
        record = self._records[self._next]
        self._next += 1
        request = record["request"]
        _compare(
            shape(request.get("tools") or [], request.get("tool_choice")),
            shape(tools, tool_choice if tools else None),
        )
        return reply_from_body(record["response"])


class TranscriptMismatch(SpecError):
    """The harness sent a request that is not the logged one. A ``SpecError`` so the agent loop
    raises it instead of ending the agent as a model failure."""


class TranscriptLLM:
    """Replays the model replies of an agent log (``run_agent``'s ``agent-*.log.jsonl``).

    ``strict``: every request must be the one logged, turn by turn (``request_sha``): a changed
    prompt, tool schema, message order or ``tool_choice`` fails at the first turn that differs.
    Use it to turn the log of a live run into a regression test of the harness and the prompts.
    """

    def __init__(self, records: list[dict], *, strict: bool = True):
        self._chats = [r for r in records if r.get("op") == "chat"]
        self._next = 0
        self.strict = strict

    @classmethod
    def from_file(cls, path: Path, *, strict: bool = True) -> TranscriptLLM:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls([json.loads(line) for line in lines if line.strip()], strict=strict)

    def complete(self, messages: list[dict], tools: list[dict], **kwargs: Any) -> Reply:
        assert self._next < len(self._chats), "transcript exhausted: more calls than logged"
        record = self._chats[self._next]
        self._next += 1
        if self.strict:
            sent = request_digest(messages, tools, kwargs.get("tool_choice"))
            if sent != record["request_sha"]:
                raise TranscriptMismatch(
                    f"turn {record['turn']}: the request differs from the logged one "
                    f"({len(messages)} messages, tools {[t['function']['name'] for t in tools]})"
                )
        return _reply_of(record)
