"""OpenAI-compatible chat-completions client built on :mod:`httpx`.

Completions are streamed (server-sent events): ``timeout_sec`` bounds the silence between two
chunks, so a long answer that keeps arriving is never cut off, and ``_STREAM_MAX_SEC`` bounds the
whole call. A router that ignores ``stream`` and answers with one JSON body is read as before.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx
from logos_engine import Reply, ToolCall, Usage

from logos_hypothesis.llm.base import RawCompletion, RetryingLLM
from logos_hypothesis.llm.models import (
    ChatMessage,
    LLMConfigError,
    LLMRateLimited,
    LLMResponseError,
    LLMTimeout,
)
from logos_hypothesis.llm.retry import call_with_retry

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Models that need ``max_completion_tokens`` and a large reasoning headroom.
_NEW_PARAM_MODELS = ("o3", "o4-mini", "gpt-5")
_NO_TEMPERATURE_MODELS = ("o3", "o4-mini")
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
_REASONING_MIN_TOKENS = 32768
_TRANSIENT_400_HINTS = (
    "rate limit",
    "ratelimit",
    "overloaded",
    "temporarily",
    "capacity",
    "throttl",
    "too many",
    "retry",
)
_USER_AGENT = "logos-hypothesis/0.1"
_STREAM_MAX_SEC = 900.0


class OpenAICompatibleLLM(RetryingLLM):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: float = 120.0,
        client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        if not base_url:
            raise LLMConfigError("llm.base_url is required for the openai_compatible provider")
        if not api_key:
            raise LLMConfigError("missing API key for the openai_compatible provider")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_sec
        self._client = client or httpx.AsyncClient(timeout=timeout_sec)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _build_body(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        msgs = [{"role": m.role, "content": m.content} for m in messages]
        body: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not model.startswith(_NO_TEMPERATURE_MODELS):
            body["temperature"] = temperature
        if model.startswith(_NEW_PARAM_MODELS):
            body["max_completion_tokens"] = max(max_tokens, _REASONING_MIN_TOKENS)
        else:
            body["max_tokens"] = max_tokens
        if json_mode:
            if model.lower().startswith(_NO_RESPONSE_FORMAT_PREFIXES):
                if msgs and msgs[0]["role"] == "system":
                    msgs[0]["content"] = _JSON_HINT + "\n\n" + msgs[0]["content"]
                else:
                    msgs.insert(0, {"role": "system", "content": _JSON_HINT})
            else:
                body["response_format"] = {"type": "json_object"}
        return body

    async def _complete(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        json_mode: bool,
        max_tokens: int,
        temperature: float,
    ) -> RawCompletion:
        body = self._build_body(
            model, messages, json_mode=json_mode, max_tokens=max_tokens, temperature=temperature
        )
        return await self._guarded(model, lambda headers: self._request(model, body, headers))

    async def _guarded(self, model: str, send: Callable[[dict[str, str]], Awaitable[T]]) -> T:
        """Run one request with the auth headers, the whole-call bound and the error mapping."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        try:
            async with asyncio.timeout(_STREAM_MAX_SEC):
                return await send(headers)
        except TimeoutError as exc:
            raise LLMTimeout(f"{model} did not finish within {_STREAM_MAX_SEC:.0f}s") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"timeout calling {model}: {exc!r}") from exc
        except httpx.TransportError as exc:
            raise LLMResponseError(
                f"transport error calling {model}: {exc!r}", retryable=True
            ) from exc

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        """``logos_engine.ToolCallingLLM``: one non-streaming call that may answer with tool
        calls. Retries like ``chat``. It does not meter: the agent loop and ``decide`` charge
        ``Reply.usage`` themselves."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if not self.model.startswith(_NO_TEMPERATURE_MODELS):
            body["temperature"] = self.temperature
        if self.model.startswith(_NEW_PARAM_MODELS):
            body["max_completion_tokens"] = max(self.max_tokens, _REASONING_MIN_TOKENS)
        else:
            body["max_tokens"] = self.max_tokens
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        async def once() -> Reply:
            return await self._guarded(self.model, lambda headers: self._post(body, headers))

        return await call_with_retry(
            once,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            label=f"model {self.model}",
            sleep=self._sleep,
        )

    async def _post(self, body: dict[str, Any], headers: dict[str, str]) -> Reply:
        response = await self._client.post(
            f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self._timeout
        )
        return self._parse_reply(response, self.model)

    def _parse_reply(self, response: httpx.Response, model: str) -> Reply:
        if response.status_code >= 400:
            self._raise_for_status(response, model)
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError(
                f"non-JSON response from {model}", status=response.status_code
            ) from exc
        if not isinstance(data, dict):
            raise LLMResponseError(f"malformed response from {model}: expected an object")
        error = data.get("error")
        if error:
            message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
            raise LLMResponseError(
                f"{model}: {message}", status=response.status_code, retryable=True
            )
        choices = data.get("choices")
        if not choices:
            raise LLMResponseError(f"malformed response from {model}: missing choices")
        message = choices[0].get("message") or {}
        calls = tuple(
            ToolCall(
                id=str(c.get("id") or ""),
                name=str((c.get("function") or {}).get("name") or ""),
                arguments=(c.get("function") or {}).get("arguments") or "{}",
            )
            for c in message.get("tool_calls") or []
        )
        raw_usage = data.get("usage")
        usage = (
            Usage(
                int(raw_usage.get("prompt_tokens", 0) or 0),
                int(raw_usage.get("completion_tokens", 0) or 0),
            )
            if isinstance(raw_usage, dict)
            else None
        )
        return Reply(content=message.get("content") or "", tool_calls=calls, usage=usage)

    async def _request(
        self, model: str, body: dict[str, Any], headers: dict[str, str]
    ) -> RawCompletion:
        async with self._client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=body,
            headers=headers,
            timeout=self._timeout,
        ) as response:
            if response.status_code < 400 and "text/event-stream" in response.headers.get(
                "content-type", ""
            ):
                return await self._read_stream(response, model)
            await response.aread()
            return self._parse(response, model)

    async def _read_stream(self, response: httpx.Response, model: str) -> RawCompletion:
        """Join the ``data:`` chunks; comment lines (keep-alives) and ``[DONE]`` carry nothing."""
        parts: list[str] = []
        usage: dict[str, Any] = {}
        finish = ""
        name = model
        chunks = 0
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
            except ValueError as exc:
                raise LLMResponseError(f"malformed stream chunk from {model}") from exc
            if not isinstance(data, dict):
                continue
            error = data.get("error")
            if error:
                message = error.get("message", str(error)) if isinstance(error, dict) else error
                raise LLMResponseError(f"{model}: {message}", retryable=True)
            name = data.get("model") or name
            usage = data.get("usage") or usage
            for choice in data.get("choices") or []:
                chunks += 1
                parts.append((choice.get("delta") or {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
        if not chunks:
            raise LLMResponseError(f"malformed response from {model}: missing choices")
        return RawCompletion(
            text="".join(parts),
            model=name,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            finish_reason=finish,
            truncated=finish == "length",
        )

    def _parse(self, response: httpx.Response, model: str) -> RawCompletion:
        status = response.status_code
        if status >= 400:
            self._raise_for_status(response, model)
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError(f"non-JSON response from {model}", status=status) from exc
        if not isinstance(data, dict):
            raise LLMResponseError(f"malformed response from {model}: expected an object")
        error = data.get("error")
        if error:
            message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
            raise LLMResponseError(f"{model}: {message}", status=status, retryable=True)
        choices = data.get("choices")
        if not choices:
            raise LLMResponseError(f"malformed response from {model}: missing choices")
        choice = choices[0]
        content = (choice.get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason") or ""
        return RawCompletion(
            text=content,
            model=data.get("model", model),
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            finish_reason=finish,
            truncated=finish == "length",
        )

    @staticmethod
    def _raise_for_status(response: httpx.Response, model: str) -> None:
        status = response.status_code
        body = response.text[:500]
        if status == 429:
            retry_after: float | None
            try:
                retry_after = float(response.headers.get("Retry-After", ""))
            except ValueError:
                retry_after = None
            raise LLMRateLimited(f"{model}: rate limited (HTTP 429)", retry_after)
        if status in (500, 502, 503, 504, 529):
            raise LLMResponseError(f"{model}: HTTP {status}", status=status, retryable=True)
        if status == 400 and any(hint in body.lower() for hint in _TRANSIENT_400_HINTS):
            raise LLMResponseError(f"{model}: HTTP 400 ({body})", status=status, retryable=True)
        raise LLMResponseError(f"{model}: HTTP {status} {body}", status=status)
