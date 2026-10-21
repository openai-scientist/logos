"""The one model client of every engine: OpenAI-compatible chat completions with tools.

Synchronous (callers run it in a worker thread). Transient failures retry within a time budget; an
outage that outlasts it raises ``ProviderUnavailable`` and the runner pauses the run. The client
never reads a key from the environment: the Platform request carries it.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent import Reply, ToolCall, Usage
from .provider import ProviderMalformed, ProviderRejected, ProviderUnavailable
from .spec import SpecError

if TYPE_CHECKING:
    from logos_contract import ModelConfig


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    base_url: str
    model: str
    timeout_sec: float = Field(default=120, gt=0)
    max_retries: int = Field(default=4, ge=0)
    retry_base_delay: float = Field(default=2.0, ge=0)
    retry_budget_sec: float = Field(default=60.0, ge=0)
    temperature: float = 0.2
    max_tokens: int = Field(default=4096, gt=0)


class ConfigError(ValueError):
    pass


_MODEL_OVERRIDES = ("timeout_sec", "max_retries", "temperature", "max_tokens")


def llm_config_from(model: ModelConfig, base: LLMConfig) -> LLMConfig:
    """Provider settings from a run request; the API key stays out of the returned config."""
    if model.provider != "openai_compatible" or not model.base_url:
        raise ConfigError("unsupported model provider")
    values = base.model_dump() | {"base_url": model.base_url, "model": model.model}
    values |= {name: model.extra[name] for name in _MODEL_OVERRIDES if name in model.extra}
    try:
        return LLMConfig.model_validate(values)
    except ValidationError as exc:
        fields = ", ".join(str(error["loc"][0]) for error in exc.errors())
        raise ConfigError(f"invalid model settings: {fields}") from None


def check_tools(tools: list[dict]) -> None:
    """Refuse an object schema with no ``properties`` key: a provider sent ``{}`` for one (live
    defect). ``"properties": {}`` declares a tool without arguments and is fine."""
    for tool in tools:
        function = tool.get("function") or {}
        params = function.get("parameters")
        if (
            isinstance(params, dict)
            and params.get("type") == "object"
            and "properties" not in params
        ):
            raise SpecError(f"tool {function.get('name')!r}: object schema has no properties")


# Backoff multipliers of retry_base_delay: 2, 5, 15, 30 s at the default.
_BACKOFF = (1.0, 2.5, 7.5, 15.0)
_RETRY_AFTER_CAP = 30.0
_TRANSIENT_400 = ("rate limit", "ratelimit", "overloaded", "temporarily", "capacity", "throttl")
_UNKNOWN_USAGE_CODES = (408, 504, 524)  # the provider may have billed the completion


def _is_transient(code: int, text: str) -> bool:
    if code in (408, 429, 529) or 500 <= code <= 599:
        return True
    return code == 400 and any(marker in text.lower() for marker in _TRANSIENT_400)


def _retry_after(response: httpx.Response | None) -> float | None:
    if response is None:
        return None
    try:
        value = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return min(max(value, 0.0), _RETRY_AFTER_CAP)


def _parse_sse(text: str) -> dict:
    """Fold ``data:`` chunks into a non-streaming body."""
    content: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    usage = None
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        chunk = json.loads(payload)
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for piece in delta.get("tool_calls") or []:
                slot = calls.setdefault(piece.get("index", 0), {"id": "", "name": "", "args": ""})
                slot["id"] = piece.get("id") or slot["id"]
                function = piece.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["args"] += function.get("arguments") or ""
    message: dict[str, Any] = {"content": "".join(content) or None}
    if calls:
        message["tool_calls"] = [
            {
                "id": slot["id"],
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["args"]},
            }
            for _, slot in sorted(calls.items())
        ]
    body: dict[str, Any] = {"choices": [{"message": message}]}
    if usage:
        body["usage"] = usage
    return body


# Reasoning models want ``max_completion_tokens`` with room to think; o3/o4-mini reject temperature.
_REASONING_MODELS = ("o1", "o3", "o4-mini", "gpt-5")
_NO_TEMPERATURE_MODELS = ("o1", "o3", "o4-mini")
REASONING_MIN_TOKENS = 32768


def sampling(model: str, temperature: float, max_tokens: int) -> dict[str, Any]:
    """The temperature and token-limit fields the model accepts (a ``provider/`` prefix ignored)."""
    name = model.rsplit("/", 1)[-1].lower()
    if not name.startswith(_REASONING_MODELS):
        return {"temperature": temperature, "max_tokens": max_tokens}
    fields: dict[str, Any] = {"max_completion_tokens": max(max_tokens, REASONING_MIN_TOKENS)}
    if not name.startswith(_NO_TEMPERATURE_MODELS):
        fields["temperature"] = temperature
    return fields


def reply_from_body(body: dict) -> Reply:
    """A chat-completion body as a ``Reply``; KeyError, IndexError, TypeError, ValueError if bad."""
    message = body["choices"][0]["message"]
    calls = tuple(
        ToolCall(id=t["id"], name=t["function"]["name"], arguments=t["function"]["arguments"])
        for t in message.get("tool_calls") or []
    )
    usage = None
    if isinstance(body.get("usage"), dict):
        usage = Usage(
            input_tokens=int(body["usage"]["prompt_tokens"]),
            output_tokens=int(body["usage"]["completion_tokens"]),
            cached_tokens=(body["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
        )
    return Reply(content=message.get("content") or "", tool_calls=calls, usage=usage)


class OpenAIClient:
    def __init__(
        self,
        cfg: LLMConfig,
        api_key: str,
        *,
        role: str = "stage",
        on_call: Callable[[dict], None] | None = None,
        transport: httpx.BaseTransport | None = None,
        recorder: Callable[[dict], None] | None = None,
    ):
        self.cfg = cfg
        self.role = role
        self.on_call = on_call
        self.recorder = recorder
        self.last_attempts: list[dict] = []
        self.max_attempts = cfg.max_retries + 1
        self._http = httpx.Client(
            timeout=cfg.timeout_sec,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def close(self) -> None:
        self._http.close()

    def _report(self, started: float, outcome: str, tokens_in, tokens_out, cached=None) -> None:
        """Usage and timing only: never the key, messages or content."""
        if self.on_call is not None:
            self.on_call(
                {
                    "role": self.role,
                    "model": self.cfg.model,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "tokens_cached": cached,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                    "outcome": outcome,
                }
            )

    def _attempt(self, status: str, tokens, code, error_type=None, **extra) -> None:
        self.last_attempts.append(
            {
                "status": status,
                "tokens_in": tokens[0],
                "tokens_out": tokens[1],
                "tokens_cached": tokens[2],
                "content": None,
                "tool_calls": [],
                "error_type": error_type,
                "status_code": code,
            }
            | extra
        )

    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        header = _retry_after(response)
        if header is not None:
            return header
        base = self.cfg.retry_base_delay * _BACKOFF[min(attempt, len(_BACKOFF) - 1)]
        return base * random.uniform(0.8, 1.2)

    def complete(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        tool_choice: str | dict | None = "required",
        metered: bool = True,
        record: bool = True,
        response_format: dict | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Reply:
        """``metered=False``: the caller charges the reply's usage (the agent loop does).
        ``response_format``, ``max_tokens`` and ``temperature`` override the config for one call."""
        check_tools(tools)
        self.last_attempts = []
        request: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,  # some providers stream unless told not to
        }
        request |= sampling(
            self.cfg.model,
            self.cfg.temperature if temperature is None else temperature,
            self.cfg.max_tokens if max_tokens is None else max_tokens,
        )
        if response_format is not None:
            request["response_format"] = response_format
        use_tools = bool(tools) and tool_choice is not None
        if use_tools:
            request |= {"tools": tools, "tool_choice": tool_choice}
        recorded = {
            "model": self.cfg.model,
            "messages": messages,
            "tools": tools if use_tools else [],
            "tool_choice": tool_choice if use_tools else None,
        }
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        slept = 0.0

        def note(status, body) -> None:
            if self.recorder is not None and record:
                self.recorder({"request": recorded, "status": status, "response": body})

        for attempt in range(self.max_attempts):
            started = time.monotonic()
            response: httpx.Response | None = None
            try:
                response = self._http.post(url, json=request)
                code = response.status_code
                text = response.text
            except httpx.RequestError as exc:
                # A timeout or dropped connection may hide processed work: usage is unknown.
                timed_out = isinstance(exc, httpx.TimeoutException)
                self._report(started, "timeout" if timed_out else "error", None, None)
                self._attempt("error", (None, None, None), None, type(exc).__name__)
                note(None, None)
                failure: Exception = exc
                code = None
            else:
                if code < 400:
                    return self._success(response, started, metered, note)
                # Any other error response did no work: zero, so an outage of retried 503s does
                # not use up the review's token cap.
                usage = None if code in _UNKNOWN_USAGE_CODES else 0
                self._report(started, "timeout" if code == 408 else "error", usage, usage)
                self._attempt("error", (usage, usage, usage), code, "HTTPStatusError")
                try:
                    note(code, response.json())
                except ValueError:
                    note(code, text)
                if not _is_transient(code, text):
                    raise ProviderRejected(f"model request rejected: HTTP {code} {text[:200]}")
                failure = RuntimeError(f"HTTP {code}")
            if attempt == self.max_attempts - 1:
                raise ProviderUnavailable(f"model request failed: {failure}") from failure
            delay = self._delay(attempt, response)
            if slept + delay > self.cfg.retry_budget_sec:
                raise ProviderUnavailable(
                    f"model outage outlasted the retry budget ({self.cfg.retry_budget_sec}s): "
                    f"{failure}"
                ) from failure
            time.sleep(delay)
            slept += delay
        raise ProviderUnavailable("model retry budget exhausted")  # max_attempts >= 1

    def _success(self, response: httpx.Response, started: float, metered: bool, note) -> Reply:
        sse = "text/event-stream" in response.headers.get("content-type", "")
        try:
            body = _parse_sse(response.text) if sse else response.json()
            reply = reply_from_body(body)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self._report(started, "error", None, None)
            self._attempt("error", (None, None, None), response.status_code, type(exc).__name__)
            note(response.status_code, response.text[:2000])
            raise ProviderMalformed(f"malformed model response: {exc!r}") from exc
        note(response.status_code, body)
        usage = reply.usage
        if metered:
            self._report(
                started,
                "ok",
                usage and usage.input_tokens,
                usage and usage.output_tokens,
                usage and usage.cached_tokens,
            )
        details = (body.get("usage") or {}).get("prompt_tokens_details") or {}
        self._attempt(
            "success",
            (
                usage and usage.input_tokens,
                usage and usage.output_tokens,
                details.get("cached_tokens"),
            ),
            response.status_code,
            content=reply.content or None,
            tool_calls=body["choices"][0]["message"].get("tool_calls") or [],
        )
        return reply
