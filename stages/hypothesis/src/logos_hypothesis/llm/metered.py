"""An LLM client that reports its tokens to the engine's usage meter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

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
