"""A scripted LLM client that meters tokens like a real one."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract import ModelConfig, ModelRole

from ..agent import Reply, ToolCall, Usage
from ..context import UsageMeter


def tool_reply(
    *calls: tuple[str, dict[str, Any]],
    usage: tuple[int, int] | None = (10, 5),
    content: str = "",
) -> Reply:
    """A scripted agent reply with these ``(tool name, arguments)`` calls. ``usage=None`` is a
    provider that reports nothing."""
    return Reply(
        content=content,
        tool_calls=tuple(
            ToolCall(id=f"call-{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(calls)
        ),
        usage=Usage(*usage) if usage else None,
    )


class FakeLLM:
    def __init__(
        self,
        role: ModelRole,
        replies: Sequence[str],
        usage: UsageMeter,
        tokens,
        calls,
        tool_replies: Sequence[Reply] = (),
    ):
        self.role = role
        self._tool_replies = list(tool_replies)
        self._tool_n = 0
        self.messages: list[list[dict[str, Any]]] = []  # what each tool-calling turn was sent
        self._replies = list(replies) or ["ok"]
        self._usage = usage
        self._tokens = tokens
        self._calls = calls
        self._n = 0

    def complete(self, prompt: Any, tools: list[dict[str, Any]] | None = None) -> Any:
        """Text in, text out; with ``tools`` it is the agent call and returns the next scripted
        ``Reply`` (the last repeats). Agent usage is metered by the agent loop, not here."""
        if tools is not None:
            self.messages.append([dict(m) for m in prompt])
            if not self._tool_replies:
                raise RuntimeError("no scripted tool replies for this role")
            reply = self._tool_replies[min(self._tool_n, len(self._tool_replies) - 1)]
            self._tool_n += 1
            return reply
        reply = self._replies[min(self._n, len(self._replies) - 1)]
        self._n += 1
        self._calls.append((self.role.value, prompt))
        self._usage.add(self.role, *self._tokens)
        return reply


class FakeLLMFactory:
    """``replies`` maps a role to its scripted answers; the last answer repeats."""

    def __init__(
        self,
        replies: Mapping[str, Sequence[str]] | None = None,
        tokens: tuple[int, int] = (10, 5),
        tool_replies: Mapping[str, Sequence[Reply]] | None = None,
    ):
        self.replies = dict(replies or {})
        self.tool_replies = dict(tool_replies or {})
        self.clients: list[FakeLLM] = []
        self.tokens = tokens
        self.calls: list[tuple[str, str]] = []
        self.configs: list[ModelConfig] = []
        self.settings: list[Any] = []

    def __call__(
        self, role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: Any = None
    ) -> FakeLLM:
        self.configs.append(config)
        self.settings.append(settings)
        client = FakeLLM(
            role,
            self.replies.get(role.value, ["ok"]),
            usage,
            self.tokens,
            self.calls,
            self.tool_replies.get(role.value, ()),
        )
        self.clients.append(client)
        return client
