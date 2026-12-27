"""The one model client of every engine: OpenAI-compatible chat completions with tools.

Synchronous (callers run it in a worker thread). Transient failures retry within a time budget; an
outage that outlasts it raises ``ProviderUnavailable`` and the runner pauses the run. The client
never reads a key from the environment: the Platform request carries it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import random
import re
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent import Reply, ToolCall, Usage
from .context import StepError
from .provider import CallDeadline, ProviderMalformed, ProviderRejected, ProviderUnavailable
from .spec import SpecError

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from logos_contract import ModelConfig, ModelRole

    from .context import UsageMeter


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    base_url: str
    model: str
    timeout_sec: float = Field(default=120, gt=0)
    max_retries: int = Field(default=4, ge=0)
    retry_base_delay: float = Field(default=2.0, ge=0)
    #: Waits of 2, 5, 15 and 30 s with a jitter of up to 20% reach about 62 s: room for every retry.
    retry_budget_sec: float = Field(default=75.0, ge=0)
    #: None: no ``temperature`` is sent (gpt-5 and o-series reject any value but 1).
    temperature: float | None = None
    max_tokens: int = Field(default=4096, gt=0)
    #: Sent to reasoning models only; None sends none (the provider's own default applies).
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None
    #: One deadline for a call: its requests and its waits. None: ``retry_budget_sec`` plus one
    #: ``timeout_sec``.
    deadline_sec: float | None = Field(default=None, gt=0)
    #: Model calls of one process (all its runs) in flight at once; see ``CallLimiter``: a gateway
    #: that takes fewer answers 429, and every call then waits out its pause.
    max_concurrent_model_calls: int = Field(default=24, ge=1)

    @property
    def call_deadline(self) -> float:
        if self.deadline_sec is not None:
            return self.deadline_sec
        return self.retry_budget_sec + self.timeout_sec


class ConfigError(ValueError):
    pass


_MODEL_OVERRIDES = (
    "timeout_sec",
    "max_retries",
    "temperature",
    "max_tokens",
    "deadline_sec",
    "reasoning_effort",
)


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


def _known(tokens: object) -> bool:
    return isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0


def settle_attempts(attempts: list[dict], max_tokens: int) -> None:
    """The one usage policy: set ``tokens`` and ``usage_bound`` on every attempt of a call.

    Input and output the provider reported count as they are (cached input is part of input) and
    have no bound. An attempt without a report (timeout, connection error, 408, 504, 524, a 2xx
    without usage) is bounded over rather than under: ``"ceiling"`` when the last attempt is a
    success that reported its input (that input plus ``max_tokens``), else ``"max_tokens"``. A 4xx
    rejection reports zero and counts zero.
    """
    final = attempts[-1] if attempts else {}
    ceiling = None
    if final.get("status") == "success" and _known(final.get("tokens_in")):
        ceiling = final["tokens_in"] + max_tokens
    for attempt in attempts:
        if _known(attempt.get("tokens_in")) and _known(attempt.get("tokens_out")):
            attempt["tokens"] = attempt["tokens_in"] + attempt["tokens_out"]
            attempt["usage_bound"] = None
        elif ceiling is not None:
            attempt["tokens"], attempt["usage_bound"] = ceiling, "ceiling"
        else:
            attempt["tokens"], attempt["usage_bound"] = max_tokens, "max_tokens"


def _is_transient(code: int, text: str) -> bool:
    if code in (408, 429, 529) or 500 <= code <= 599:
        return True
    return code == 400 and any(marker in text.lower() for marker in _TRANSIENT_400)


#: The error codes with which the Platform model gateway refuses a lease, not the request.
_LEASE_REFUSALS = {401: "invalid_api_key", 403: "run_not_active", 409: "run_not_active"}


def _lease_refused(code: int, response: httpx.Response) -> bool:
    if code not in _LEASE_REFUSALS:
        return False
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return False
    return isinstance(error, dict) and error.get("code") == _LEASE_REFUSALS[code]


def _forced_choice_refused(code: int, text: str) -> bool:
    """A provider that takes only ``auto`` (a model that reasons before it answers) refuses a
    ``tool_choice`` that makes the model call a tool."""
    low = text.lower()
    return code == 400 and "tool_choice" in low and "not supported" in low


def _ask_for_tool(tool_choice: str | dict) -> dict[str, str]:
    """The words that ask for the call ``tool_choice`` would have forced."""
    name = tool_choice.get("function", {}).get("name") if isinstance(tool_choice, dict) else None
    ask = f"call the `{name}` tool" if name else "call one of your tools"
    return {"role": "user", "content": f"Now {ask}; your answer goes in its arguments."}


def _retry_after(response: httpx.Response | None) -> float | None:
    if response is None:
        return None
    try:
        value = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return min(max(value, 0.0), _RETRY_AFTER_CAP)


#: A provider that says when its usage limit resets: "reset after 25m 41s", "resets in 1h 3m".
_RESETS = re.compile(
    r"\bresets? (?:after|in) (?=\d)"
    r"(?:(?P<d>\d+)\s*d)?\s*(?:(?P<h>\d+)\s*h)?\s*(?:(?P<m>\d+)\s*m)?\s*(?:(?P<s>\d+)\s*s)?",
    re.I,
)


def _opens_in(response: httpx.Response | None) -> float | None:
    """Seconds until the provider says it answers again, uncapped. None: it does not say."""
    if response is None:
        return None
    said = _RESETS.search(response.text)
    if said and any(said.groupdict().values()):
        d, h, m, s = (int(said[unit] or 0) for unit in "dhms")
        return float(((d * 24 + h) * 60 + m) * 60 + s)
    try:
        return max(float(response.headers.get("retry-after", "")), 0.0)
    except ValueError:
        return None


def _parse_sse(text: str) -> dict:
    """Fold ``data:`` chunks into a non-streaming body."""
    content: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    usage = None
    finish_reason = None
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
            finish_reason = choice.get("finish_reason") or finish_reason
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
    body: dict[str, Any] = {"choices": [{"message": message, "finish_reason": finish_reason}]}
    if usage:
        body["usage"] = usage
    return body


# Reasoning models want ``max_completion_tokens`` with room to think; o3/o4-mini reject temperature.
_REASONING_MODELS = ("o1", "o3", "o4-mini")
_NO_TEMPERATURE_MODELS = ("o1", "o3", "o4-mini")
REASONING_MIN_TOKENS = 32768
_GPT_GENERATION = re.compile(r"gpt-(\d+)")


def _is_reasoning(name: str) -> bool:
    """An o-series model, or a ``gpt-N`` of generation 5 or later (``gpt-6-luna``)."""
    if name.startswith(_REASONING_MODELS):
        return True
    found = _GPT_GENERATION.match(name)
    return found is not None and int(found.group(1)) >= 5


def request_max_tokens(model: str, max_tokens: int) -> int:
    """The reply limit a request to ``model`` really sends (reasoning models get room to think)."""
    name = model.rsplit("/", 1)[-1].lower()
    if _is_reasoning(name):
        return max(max_tokens, REASONING_MIN_TOKENS)
    return max_tokens


def sampling(
    model: str,
    temperature: float | None,
    max_tokens: int,
    reasoning_effort: str | None = None,
    *,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """The temperature, token-limit and reasoning-effort fields the model accepts (a
    ``provider/`` prefix ignored). ``temperature`` None sends none: the provider's own default
    applies. ``reasoning_effort`` is sent to a reasoning model only; None sends none.
    ``max_output_tokens`` is an explicit reply limit, including reasoning, with no floor."""
    if max_output_tokens is not None and max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be positive")
    limit = (
        request_max_tokens(model, max_tokens) if max_output_tokens is None else max_output_tokens
    )
    name = model.rsplit("/", 1)[-1].lower()
    if not _is_reasoning(name):
        fields: dict[str, Any] = {"max_tokens": limit}
    else:
        fields = {"max_completion_tokens": limit}
        if reasoning_effort is not None:
            fields["reasoning_effort"] = reasoning_effort
        if name.startswith(_NO_TEMPERATURE_MODELS):
            return fields
    if temperature is not None:
        fields["temperature"] = temperature
    return fields


class CallLimiter:
    """The model calls of one process: a bounded number in flight, and one pause for all of them.

    Calls run in worker threads of every run of the engine. A call takes a slot before it posts
    and gives it back when the gateway answers. A call that gets 429 or ``Retry-After`` pauses the
    limiter, so every call waits out the gateway's pause, not only the one that was told. The same
    two ideas are in ``aiolimiter`` (a bounded leaky bucket for asyncio) and in ``tenacity``
    (per-call waits, no shared state); neither fits threads that share one pause and one cap.
    """

    _SLICE = 0.5  # a waiting call looks at its run's checkpoint this often

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._cond = threading.Condition()
        self._in_flight = 0
        self._paused_until = 0.0

    def acquire(
        self,
        limit: int,
        checkpoint: Callable[[], None] | None = None,
        until: float | None = None,
    ) -> bool:
        """Wait for a free slot (fewer than ``limit`` in flight) and for any pause to end.
        ``checkpoint`` runs while waiting; it raises when the run must stop. With ``until`` (a
        point of the limiter's clock) the wait ends there: False, and no slot is taken."""
        while True:
            with self._cond:
                now = self._clock()
                if self._in_flight < limit and now >= self._paused_until:
                    self._in_flight += 1
                    return True
                if until is not None and now >= until:
                    return False
                left = self._paused_until - now
                wait = min(self._SLICE, left) if left > 0 else self._SLICE
                self._cond.wait(min(wait, until - now) if until is not None else wait)
            if checkpoint is not None:
                checkpoint()

    def release(self) -> None:
        with self._cond:
            self._in_flight -= 1
            self._cond.notify_all()

    def pause(self, seconds: float) -> float:
        """No call starts for ``seconds``; a longer pause already set stays. Returns the end."""
        with self._cond:
            until = self._clock() + seconds
            self._paused_until = max(self._paused_until, until)
            return until

    def clear_pause(self, until: float) -> None:
        """End the pause ``pause`` returned, unless another call has set a longer one since."""
        with self._cond:
            if self._paused_until == until:
                self._paused_until = 0.0
                self._cond.notify_all()

    def paused_until(self) -> float:
        with self._cond:
            return self._paused_until


#: The limiter every client of this process uses: one engine process, one gateway budget.
CALL_LIMITER = CallLimiter()


def _count(value: object) -> int | None:
    return value if _known(value) else None  # type: ignore[return-value]  # _known checks int


def _usage_of(raw: object) -> Usage | None:
    """The usage block of a reply, read leniently: ``prompt_tokens``/``completion_tokens`` or
    ``input_tokens``/``output_tokens``. A missing, null or malformed count makes the whole usage
    unknown (None), which the usage policy charges at the ceiling."""
    if not isinstance(raw, dict):
        return None
    tokens_in = _count(raw.get("prompt_tokens", raw.get("input_tokens")))
    tokens_out = _count(raw.get("completion_tokens", raw.get("output_tokens")))
    if tokens_in is None or tokens_out is None:
        return None
    details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details")
    cached = _count(details.get("cached_tokens")) if isinstance(details, dict) else None
    if cached is None:  # gateways that report the cache at the top of the block
        for name in ("cache_read_input_tokens", "prompt_cache_hit_tokens"):
            cached = _count(raw.get(name))
            if cached is not None:
                break
    return Usage(input_tokens=tokens_in, output_tokens=tokens_out, cached_tokens=cached)


def reply_from_body(body: dict) -> Reply:
    """A chat-completion body as a ``Reply``; KeyError, IndexError, TypeError, ValueError if bad."""
    choice = body["choices"][0]
    message = choice["message"]
    calls = tuple(
        ToolCall(id=t["id"], name=t["function"]["name"], arguments=t["function"]["arguments"])
        for t in message.get("tool_calls") or []
    )
    reason = choice.get("finish_reason")
    return Reply(
        content=message.get("content") or "",
        tool_calls=calls,
        usage=_usage_of(body.get("usage")),
        finish_reason=reason if isinstance(reason, str) else None,
    )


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
        usage: UsageMeter | None = None,
        limiter: CallLimiter | None = None,
    ):
        """``usage``: the run's meter. The client charges what it reports (see ``complete``).
        ``limiter``: the process-wide call limiter (``CALL_LIMITER``)."""
        self.cfg = cfg
        self.usage = usage
        self.role = role
        self.on_call = on_call
        self.recorder = recorder
        self.limiter = CALL_LIMITER if limiter is None else limiter
        self.max_attempts = cfg.max_retries + 1  # the default; ``complete(max_attempts=)`` per call
        self.checkpoint: Callable[[], None] | None = None
        self._usage_keys_logged = False
        #: Set once the provider refused a forced ``tool_choice``: later calls ask in words.
        self.auto_only = False
        self._http = httpx.Client(
            timeout=cfg.timeout_sec,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def close(self) -> None:
        self._http.close()

    def _post(self, url: str, request: dict, limit: float) -> httpx.Response:
        """One request whose whole exchange ends within ``limit`` seconds. httpx's timeout bounds
        each wait for the next bytes, not the reply: a provider that sends its reply a little at a
        time keeps the call open far past its deadline (a call of 180 s ran for 40 minutes).
        Reading the reply as a stream checks the clock between its parts."""
        end = time.monotonic() + limit
        with self._http.stream("POST", url, json=request, timeout=limit) as response:
            parts = []
            for part in response.iter_bytes():
                parts.append(part)
                if time.monotonic() > end:
                    raise httpx.ReadTimeout(
                        f"the reply outlasted {limit:g}s", request=response.request
                    )
            # The body as read, so ``.text`` and ``.json()`` work after the stream is closed.
            response._content = b"".join(parts)
        return response

    def bind_checkpoint(self, checkpoint: Callable[[], None]) -> None:
        """``checkpoint`` runs between the tries of a call; it raises when the run must stop."""
        self.checkpoint = checkpoint

    @property
    def reply_cap(self) -> int:
        """The reply limit a call sends when it does not override ``max_tokens``."""
        return request_max_tokens(self.cfg.model, self.cfg.max_tokens)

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

    @staticmethod
    def _attempt(attempts: list[dict], status: str, tokens, code, error_type=None, **extra) -> None:
        attempts.append(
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
        max_output_tokens: int | None = None,
        reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None,
        temperature: float | None = None,
        max_attempts: int | None = None,
        deadline_sec: float | None = None,
        deadline_at: float | None = None,
    ) -> Reply:
        """With a ``usage`` meter the client charges the call (``settle_attempts`` is the policy):
        reported usage, and for attempts without a report the bound, with a ``usage.assumed``
        activity. ``metered=False``: the client charges nothing and the caller charges every
        attempt (the agent loop does, from ``Reply.attempts`` or the error's ``attempts``).
        The attempts belong to this call, so one client serves concurrent calls.
        ``response_format``, ``max_tokens``, ``temperature`` and ``max_attempts`` override the
        config for one call. ``max_output_tokens`` sets the exact reply limit, and
        ``reasoning_effort`` overrides the model's configured effort for one call.
        Every provider error that leaves ``complete`` carries ``attempts``.

        ``deadline_sec`` is the caller's own limit for this call, below the config's deadline, and
        ``deadline_at`` the same limit as a point of ``time.monotonic``, so a caller that waits on
        its own clock and the client end together. The caller's limit counts the wait for a slot
        of the limiter. When it runs out the HTTP request is cut, its slot goes back to the
        limiter, and the call raises ``CallDeadline`` instead of retrying. A provider that keeps
        failing until the limit is an outage (``ProviderUnavailable``), not a timeout."""
        check_tools(tools)
        if deadline_at is not None:
            left_at = deadline_at - time.monotonic()
            deadline_sec = left_at if deadline_sec is None else min(deadline_sec, left_at)
        attempts: list[dict] = []
        tries = self.max_attempts if max_attempts is None else max(1, max_attempts)
        request: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            # A streamed reply starts as soon as the model does: a proxy in front of the provider
            # that cuts a request with no answer after a fixed time (100 s at Cloudflare) does
            # not cut a long call. The parts are folded into one reply (``_parse_sse``), and the
            # last part carries the usage.
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request |= sampling(
            self.cfg.model,
            self.cfg.temperature if temperature is None else temperature,
            self.cfg.max_tokens if max_tokens is None else max_tokens,
            self.cfg.reasoning_effort if reasoning_effort is None else reasoning_effort,
            max_output_tokens=max_output_tokens,
        )
        request_max = (
            request["max_completion_tokens"]
            if "max_completion_tokens" in request
            else request["max_tokens"]
        )
        if response_format is not None:
            request["response_format"] = response_format
        use_tools = bool(tools) and tool_choice is not None
        if use_tools:
            request |= {"tools": tools, "tool_choice": tool_choice}
        forced = use_tools and tool_choice not in ("auto", "none")

        def ask_in_words() -> None:
            # the model is free to answer in words; the agent asks again when it does
            request["tool_choice"] = "auto"
            request["messages"] = [*messages, _ask_for_tool(tool_choice)]

        if forced and self.auto_only:
            ask_in_words()
        recorded = {
            "model": self.cfg.model,
            "messages": messages,
            "tools": tools if use_tools else [],
            "tool_choice": tool_choice if use_tools else None,
        }
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        slept = 0.0
        began = time.monotonic()
        deadline = self.cfg.call_deadline
        if deadline_sec is not None:
            deadline = min(deadline, deadline_sec)
        failure: Exception = RuntimeError("no attempt made")
        # Whether the limit in force is the caller's: a shorter deadline of the config that cuts a
        # request is the provider's slowness, an outage that pauses the run.
        own = deadline_sec is not None and deadline_sec <= self.cfg.call_deadline
        # True while the last failure is a request the caller's own limit cut: only that ends the
        # call as a timeout. Errors of the provider until the limit are an outage.
        cut = False

        def caller_deadline_passed(extra: float = 0.0) -> bool:
            return deadline_sec is not None and time.monotonic() - began + extra >= deadline

        def out_of_time() -> Exception:
            if own and (cut or not attempts):
                return CallDeadline(f"the call outlasted its limit ({deadline:g}s): {failure}")
            return ProviderUnavailable(
                f"model call outlasted its deadline ({deadline:g}s): {failure}"
            )

        def note(status, body) -> None:
            if self.recorder is not None and record:
                self.recorder({"request": recorded, "status": status, "response": body})

        try:
            for attempt in range(tries):
                if self.checkpoint is not None:
                    self.checkpoint()
                started = time.monotonic()
                left = deadline - (started - began)
                if left <= 0 and (attempt or deadline_sec is not None):
                    raise out_of_time() from failure
                response: httpx.Response | None = None
                if deadline_sec is None:
                    # Waiting for a slot or a pause is not part of the config's deadline.
                    self.limiter.acquire(self.cfg.max_concurrent_model_calls, self.checkpoint)
                    began += time.monotonic() - started
                elif not self.limiter.acquire(
                    self.cfg.max_concurrent_model_calls, self.checkpoint, until=started + left
                ):
                    # the caller's limit counts the wait for a slot, as the caller's clock does
                    cut = own
                    raise out_of_time() from failure
                started = time.monotonic()
                left = deadline - (started - began)
                try:
                    try:
                        response = self._post(
                            url, request, min(self.cfg.timeout_sec, max(left, 0.001))
                        )
                        if (
                            forced
                            and not self.auto_only
                            and _forced_choice_refused(response.status_code, response.text)
                        ):
                            # the refusal did no work: send the same call again at once
                            self.auto_only = True
                            ask_in_words()
                            log.info("the provider takes no forced tool_choice; asking in words")
                            started = time.monotonic()
                            left = deadline - (started - began)
                            response = self._post(
                                url, request, min(self.cfg.timeout_sec, max(left, 0.001))
                            )
                    finally:
                        self.limiter.release()
                    code = response.status_code
                    text = response.text
                except httpx.RequestError as exc:
                    # A timeout or dropped connection may hide processed work: usage is unknown.
                    timed_out = isinstance(exc, httpx.TimeoutException)
                    cut = timed_out and own and left < self.cfg.timeout_sec
                    self._report(started, "timeout" if timed_out else "error", None, None)
                    self._attempt(attempts, "error", (None, None, None), None, type(exc).__name__)
                    note(None, None)
                    failure = exc
                    code = None
                else:
                    cut = False
                    if code < 400:
                        reply = self._success(response, started, metered, note, attempts)
                        settle_attempts(attempts, request_max)
                        return dataclasses.replace(reply, attempts=tuple(attempts))
                    # Any other error response did no work: zero, so an outage of retried 503s does
                    # not use up the review's token cap.
                    usage = None if code in _UNKNOWN_USAGE_CODES else 0
                    self._report(started, "timeout" if code == 408 else "error", usage, usage)
                    self._attempt(attempts, "error", (usage, usage, usage), code, "HTTPStatusError")
                    try:
                        note(code, response.json())
                    except ValueError:
                        note(code, text)
                    if _lease_refused(code, response):
                        # the Platform gateway no longer takes this lease (it ran out, or the
                        # run is not active): pause, and a resume brings fresh leases
                        raise ProviderUnavailable(f"model lease refused: HTTP {code} {text[:200]}")
                    if not _is_transient(code, text):
                        raise ProviderRejected(f"model request rejected: HTTP {code} {text[:200]}")
                    failure = RuntimeError(f"HTTP {code}")
                delay = self._delay(attempt, response)
                if caller_deadline_passed(0.0 if attempt == tries - 1 else delay):
                    raise out_of_time() from failure
                opens_in = _opens_in(response)
                if opens_in is not None and slept + opens_in > self.cfg.retry_budget_sec:
                    # Asking again before then gets the same refusal: the runner waits it out.
                    raise ProviderUnavailable(
                        f"the model provider opens again in {opens_in:.0f} s: {failure}",
                        opens_in=opens_in,
                    ) from failure
                if attempt == tries - 1:
                    raise ProviderUnavailable(f"model request failed: {failure}") from failure
                if time.monotonic() - began + delay >= deadline:
                    raise ProviderUnavailable(
                        f"model call outlasted its deadline ({deadline:g}s): {failure}"
                    ) from failure
                if slept + delay > self.cfg.retry_budget_sec:
                    raise ProviderUnavailable(
                        f"model outage outlasted the retry budget ({self.cfg.retry_budget_sec}s): "
                        f"{failure}"
                    ) from failure
                pause = None
                if code == 429 or _retry_after(response) is not None:
                    pause = self.limiter.pause(delay)  # every call of the process waits it out
                try:
                    time.sleep(delay)
                finally:
                    if pause is not None:
                        self.limiter.clear_pause(pause)
                slept += delay
            raise ProviderUnavailable("model retry budget exhausted")  # tries >= 1
        except BaseException as exc:
            settle_attempts(attempts, request_max)
            exc.attempts = tuple(attempts)  # type: ignore[attr-defined] - the caller charges them
            raise
        finally:
            self._settle(attempts, metered, request_max)

    def _settle(self, attempts: list[dict], metered: bool, max_tokens: int) -> None:
        """Charge the call to the usage meter once it is over (success, failure or pause)."""
        settle_attempts(attempts, max_tokens)
        if self.usage is None or not metered:
            return  # unmetered: the caller charges every attempt
        for attempt in attempts:
            if attempt["usage_bound"] is None:
                continue  # reported usage was charged when it arrived; a 4xx counts zero
            self.usage.assume(self.role, attempt["tokens"], attempt["usage_bound"])

    def _log_usage_keys(self, body: Any) -> None:
        """Log the field names of the provider's usage block once: names only, never values."""
        if self._usage_keys_logged:
            return
        raw = body.get("usage") if isinstance(body, dict) else None
        if isinstance(raw, dict):
            self._usage_keys_logged = True
            log.info("provider usage keys: %s", sorted(str(key) for key in raw))

    def _success(
        self, response: httpx.Response, started: float, metered: bool, note, attempts: list[dict]
    ) -> Reply:
        sse = "text/event-stream" in response.headers.get("content-type", "")
        try:
            body = _parse_sse(response.text) if sse else response.json()
            reply = reply_from_body(body)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self._report(started, "error", None, None)
            self._attempt(
                attempts, "error", (None, None, None), response.status_code, type(exc).__name__
            )
            note(response.status_code, response.text[:2000])
            raise ProviderMalformed(f"malformed model response: {exc!r}") from exc
        note(response.status_code, body)
        self._log_usage_keys(body)
        usage = reply.usage
        if metered:
            if self.usage is not None and usage is not None:
                self.usage.add(
                    self.role, usage.input_tokens, usage.output_tokens, usage.cached_tokens or 0
                )
            self._report(
                started,
                "ok",
                usage and usage.input_tokens,
                usage and usage.output_tokens,
                usage and usage.cached_tokens,
            )
        self._attempt(
            attempts,
            "success",
            (
                usage and usage.input_tokens,
                usage and usage.output_tokens,
                usage and usage.cached_tokens,
            ),
            response.status_code,
            content=reply.content or None,
            tool_calls=body["choices"][0]["message"].get("tool_calls") or [],
        )
        return reply


def model_client(
    role: ModelRole, model: ModelConfig, usage: UsageMeter, *, retry_base_delay: float | None = None
) -> OpenAIClient:
    """The client of one model role, built from the model the Platform sent with the run.

    It charges ``usage`` under the role. A missing key or an unusable model is a
    ``VALIDATION_ERROR`` of the run. ``retry_base_delay`` overrides the client's backoff base.
    """
    key = model.api_key.get_secret_value() if model.api_key else ""
    if not key:
        raise StepError("VALIDATION_ERROR", f"missing api_key for the {role.value} model")
    base = LLMConfig(base_url="https://unset.invalid", model="unset")
    if retry_base_delay is not None:
        base = base.model_copy(update={"retry_base_delay": retry_base_delay})
    try:
        cfg = llm_config_from(model, base)
    except ConfigError as exc:
        raise StepError("VALIDATION_ERROR", str(exc)) from None
    return OpenAIClient(cfg, key, role=role.value, usage=usage)
