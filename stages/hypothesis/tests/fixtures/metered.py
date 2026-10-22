"""Test double: reports a fixture LLM's tokens to the engine's usage meter. The real client
(``OpenAICompatibleLLM``) charges the meter itself."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any, Protocol

from logos_engine import Reply

from logos_hypothesis.llm.models import ChatMessage, LLMPort, LLMResponse


class TokenMeter(Protocol):
    """``logos_engine.UsageMeter`` (tokens by role; the Platform prices them)."""

    def add(self, role: str, input_tokens: int, output_tokens: int) -> None: ...


class MeteredLLM:
    def __init__(self, inner: LLMPort, meter: TokenMeter, role: str) -> None:
        self._inner = inner
        self._meter = meter
        self._role = role

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        response = await self._inner.chat(
            messages,
            system=system,
            json_mode=json_mode,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._meter.add(self._role, response.prompt_tokens, response.completion_tokens)
        return response

    @property
    def max_tokens(self) -> int | None:
        """What the agent loop charges a reply that reports no usage."""
        return getattr(self._inner, "max_tokens", None)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> Reply:
        """``logos_engine.ToolCallingLLM``. Not metered here: the caller charges ``Reply.usage``
        to the usage meter, so counting it again would double it. Only the keyword arguments the
        inner client accepts are passed on (``run_agent`` sends ``tool_choice`` on a final turn)."""
        params = inspect.signature(self._inner.complete).parameters  # type: ignore[attr-defined]
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        return self._inner.complete(messages, tools, **kwargs)  # type: ignore[attr-defined]
