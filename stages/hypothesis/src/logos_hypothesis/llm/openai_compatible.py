"""The hypothesis model client: an adapter over the shared ``logos_engine.OpenAIClient``.

The shared client owns the wire format (it also parses a provider that streams anyway), the
retries and the error types. This adapter adds what the stage needs: JSON mode through a system
hint for a model without ``response_format``, and thinking-tag stripping of a text reply. A
provider error, an outage (``ProviderUnavailable``) too, propagates, and the runner pauses the run.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import httpx
from logos_engine import LLMConfig, OpenAIClient, Reply, UsageMeter

from logos_hypothesis.llm.models import LLMConfigError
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

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | dict | None = "auto",
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None,
        temperature: float | None = None,
        max_attempts: int | None = None,
        deadline_sec: float | None = None,
        deadline_at: float | None = None,
    ) -> Reply:
        """``logos_engine.ToolCallingLLM``; the agent loop runs it in a thread and charges every
        attempt itself, of a reply and of a failure (the client charges none). Provider errors
        propagate. With no tools it serves a text call: the JSON hint for a model without
        ``response_format``, and thinking tags stripped from the reply."""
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
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_attempts=max_attempts,
            deadline_sec=deadline_sec,
            deadline_at=deadline_at,
        )
        if not tools and self.strip_thinking:
            reply = replace(reply, content=strip_thinking_tags(reply.content))
        return reply
