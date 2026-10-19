"""A scripted LLM client that meters tokens like a real one."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract import ModelConfig, ModelRole

from ..context import UsageMeter


class FakeLLM:
    def __init__(self, role: ModelRole, replies: Sequence[str], usage: UsageMeter, tokens, calls):
        self.role = role
        self._replies = list(replies) or ["ok"]
        self._usage = usage
        self._tokens = tokens
        self._calls = calls
        self._n = 0

    def complete(self, prompt: str) -> str:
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
    ):
        self.replies = dict(replies or {})
        self.tokens = tokens
        self.calls: list[tuple[str, str]] = []
        self.configs: list[ModelConfig] = []
        self.settings: list[Any] = []

    def __call__(
        self, role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: Any = None
    ) -> FakeLLM:
        self.configs.append(config)
        self.settings.append(settings)
        return FakeLLM(role, self.replies.get(role.value, ["ok"]), usage, self.tokens, self.calls)
