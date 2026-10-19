"""Base class shared by providers: bounded retry, thinking-tag stripping and run-time tuning."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from logos_hypothesis.llm.models import ChatMessage, LLMConfigError, LLMResponse
from logos_hypothesis.llm.parsing import strip_thinking_tags
from logos_hypothesis.llm.retry import call_with_retry


@dataclass(frozen=True)
class RawCompletion:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    truncated: bool = False


class RetryingLLM(ABC):
    """One model with bounded retries."""

    def __init__(
        self,
        model: str,
        *,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        temperature: float = 0.4,
        max_tokens: int = 4096,
        strip_thinking: bool = True,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not model:
            raise LLMConfigError("llm.model is required")
        self.model = model
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.strip_thinking = strip_thinking
        self._sleep = sleep

    @abstractmethod
    async def _complete(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int,
        temperature: float,
    ) -> RawCompletion: ...

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        full: list[ChatMessage] = list(messages)
        if system:
            full.insert(0, ChatMessage("system", system))
        tokens = max_tokens or self.max_tokens
        temp = self.temperature if temperature is None else temperature
        raw = await call_with_retry(
            lambda: self._complete(
                self.model, full, json_mode=json_mode, max_tokens=tokens, temperature=temp
            ),
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            label=f"model {self.model}",
            sleep=self._sleep,
        )
        return self._to_response(raw)

    def _to_response(self, raw: RawCompletion) -> LLMResponse:
        text = strip_thinking_tags(raw.text) if self.strip_thinking else raw.text
        return LLMResponse(
            text=text,
            model=raw.model,
            prompt_tokens=raw.prompt_tokens,
            completion_tokens=raw.completion_tokens,
            finish_reason=raw.finish_reason,
            truncated=raw.truncated,
        )
