"""The hypothesis model client: an async adapter over the shared ``logos_engine.OpenAIClient``.

The shared client owns the wire format (it also parses a provider that streams anyway), the
retries, the usage policy (it charges the run's meter) and the error types. This adapter adds what
the stage needs: the system prompt, JSON mode, thinking-tag stripping and the ``ChatMessage``
shape. A provider outage (``ProviderUnavailable``)
is not turned into an ``LLMError``: it propagates, and the runner pauses the run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import httpx
from logos_engine import (
    LLMConfig,
    OpenAIClient,
    ProviderMalformed,
    ProviderRejected,
    Reply,
    UsageMeter,
)

from logos_hypothesis.llm.models import ChatMessage, LLMConfigError, LLMResponse, LLMResponseError
from logos_hypothesis.llm.parsing import strip_thinking_tags

# Providers that reject ``response_format``; JSON is requested through a system hint instead.
_NO_RESPONSE_FORMAT_PREFIXES = (
    "claude",
    "deepseek",
    "qwen",
    "yi-",
    "glm",
    "moonshot",
    "minimax",
    "doubao",
    "abab",
    "hunyuan",
    "ernie",
    "spark",
    "gemma",
)
_JSON_HINT = (
    "You MUST respond with valid JSON only. Do not include any text outside the JSON object."
)


class OpenAICompatibleLLM:
    def __init__(
        self,
        cfg: LLMConfig,
        api_key: str,
        *,
        strip_thinking: bool = True,
        transport: httpx.BaseTransport | None = None,
        usage: UsageMeter | None = None,
        role: str = "stage",
    ) -> None:
        if not cfg.model:
            raise LLMConfigError("llm.model is required")
        if not cfg.base_url:
            raise LLMConfigError("llm.base_url is required for the openai_compatible provider")
        if not api_key:
            raise LLMConfigError("missing API key for the openai_compatible provider")
        self.cfg = cfg
        self.strip_thinking = strip_thinking
        self._client = OpenAIClient(cfg, api_key, role=role, transport=transport, usage=usage)

    @property
    def model(self) -> str:
        return self.cfg.model

    @property
    def max_tokens(self) -> int:
        return self.cfg.max_tokens

    @property
    def temperature(self) -> float:
        return self.cfg.temperature

    def close(self) -> None:
        self._client.close()

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        wire = [{"role": m.role, "content": m.content} for m in messages]
        if system:
            wire.insert(0, {"role": "system", "content": system})
        response_format = None
        if json_mode:
            if self.model.lower().startswith(_NO_RESPONSE_FORMAT_PREFIXES):
                if wire and wire[0]["role"] == "system":
                    wire[0]["content"] = _JSON_HINT + "\n\n" + wire[0]["content"]
                else:
                    wire.insert(0, {"role": "system", "content": _JSON_HINT})
            else:
                response_format = {"type": "json_object"}
        try:
            reply = await asyncio.to_thread(
                self._client.complete,
                wire,
                [],
                tool_choice=None,
                response_format=response_format,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except (ProviderRejected, ProviderMalformed) as exc:
            raise LLMResponseError(f"{self.model}: {exc}") from exc
        usage = reply.usage
        text = strip_thinking_tags(reply.content) if self.strip_thinking else reply.content
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=usage.input_tokens if usage else 0,
            completion_tokens=usage.output_tokens if usage else 0,
            finish_reason=reply.finish_reason,
            truncated=reply.finish_reason == "length",
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | dict | None = "auto",
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Reply:
        """``logos_engine.ToolCallingLLM``; the agent loop runs it in a thread and charges every
        attempt itself, of a reply and of a failure (the client charges none). Provider errors
        propagate. With no tools it serves a text call as :meth:`chat` does: the same JSON hint
        for a model without ``response_format``, and thinking tags stripped from the reply."""
        wire = [dict(m) for m in messages]
        if response_format and self.model.lower().startswith(_NO_RESPONSE_FORMAT_PREFIXES):
            if wire and wire[0]["role"] == "system":
                wire[0]["content"] = _JSON_HINT + "\n\n" + wire[0]["content"]
            else:
                wire.insert(0, {"role": "system", "content": _JSON_HINT})
            response_format = None
        reply = self._client.complete(
            wire,
            tools,
            tool_choice=tool_choice if tools else None,
            metered=False,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if not tools and self.strip_thinking:
            reply = replace(reply, content=strip_thinking_tags(reply.content))
        return reply
