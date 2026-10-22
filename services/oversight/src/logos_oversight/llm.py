"""OpenAI-compatible chat client with tool calling. Never logs messages or the key."""

import asyncio
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import httpx
from logos_contract import ModelConfig, TokenUsage
from logos_engine import (
    ConfigError,
    LLMConfig,
    OpenAIClient,
    ProviderError,
    Reply,
    TokenBudget,
    Usage,
    llm_config_from,
)

__all__ = ["ChatLLM", "LLMError", "Meter", "Reply", "SharedClientLLM"]

#: What the model may answer at most, and so what an attempt of unknown usage is charged.
MAX_TOKENS = 4096
TEMPERATURE = 0.2


class LLMError(RuntimeError):
    pass


@dataclass
class Meter:
    """Token usage per role for one consultation. Every ``add`` also charges ``budget`` (the job
    root), or ``to`` when the caller names a budget below it."""

    budget: TokenBudget
    usage: dict[str, TokenUsage] = field(default_factory=dict)

    def add(
        self,
        role: str,
        tokens_in: int,
        tokens_out: int,
        cached_tokens: int = 0,
        *,
        to: TokenBudget | None = None,
    ) -> None:
        current = self.usage.setdefault(role, TokenUsage())
        current.input_tokens += tokens_in
        current.output_tokens += tokens_out
        current.cached_tokens += max(0, cached_tokens)
        (to or self.budget).charge(tokens_in + tokens_out)

    @property
    def total(self) -> int:
        return sum(u.input_tokens + u.output_tokens for u in self.usage.values())


class ChatLLM(Protocol):
    """What ``run_agent`` needs (``ToolCallingLLM``). The reply carries its usage, failed
    attempts included; the agent loop charges it, the client does not."""

    #: The most one reply may use; the agent loop projects the next call with it.
    max_tokens: int
    #: The Meter role (lead or critic) the agent loop charges.
    role: str

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Reply: ...


class SharedClientLLM:
    """One role (lead or critic) of one consultation, on the shared engine client.

    ``tool_choice`` is "auto" when tools are given, unless the caller forces one."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        role: str,
        meter: Meter,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ):
        if cfg.provider != "openai_compatible":
            raise LLMError("only openai_compatible models are supported")
        if not cfg.base_url or cfg.api_key is None:
            raise LLMError("model base_url and api_key are required")
        self.role = role
        self.meter = meter
        self._key = cfg.api_key.get_secret_value()
        base = LLMConfig(
            base_url=cfg.base_url,
            model=cfg.model,
            timeout_sec=timeout,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        try:
            llm_cfg = llm_config_from(cfg, base)
        except ConfigError as exc:
            raise LLMError(str(exc)) from exc
        self.max_tokens = llm_cfg.max_tokens
        self.client = OpenAIClient(llm_cfg, self._key, role=role, transport=transport)

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def _attempts_usage(self) -> Usage | None:
        """Every attempt, failed ones too: unknown usage at ``max_tokens``, a 4xx zero."""
        attempts = self.client.last_attempts
        if not attempts:
            return None
        return Usage(
            sum(a["tokens_in"] or 0 for a in attempts),
            sum(self.max_tokens if a["tokens_out"] is None else a["tokens_out"] for a in attempts),
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Reply:
        choice = (tool_choice or "auto") if tools else None
        usage: Usage | None = None
        try:
            reply = await asyncio.to_thread(
                self.client.complete, messages, tools, tool_choice=choice, metered=False
            )
            usage = self._attempts_usage() or reply.usage
            return replace(reply, usage=usage)
        except ProviderError as exc:
            raise LLMError(self._scrub(str(exc))) from exc
        finally:
            if usage is None:  # no reply reaches the agent loop, so nobody else charges these
                charged = self._attempts_usage()
                if charged is not None:
                    self.meter.add(self.role, charged.input_tokens, charged.output_tokens)
