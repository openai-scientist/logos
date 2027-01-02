"""Where the model is: 9Router's OpenAI-compatible endpoint, read from the environment.

The key goes into the HTTP client and the log scrubber, nowhere else: its ``repr`` is hidden, and
the SDK's tracing stays in this process (``tracing.local_tracing``): nothing is sent to OpenAI.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import httpx
from agents import ModelSettings, OpenAIChatCompletionsModel, OpenAIResponsesModel
from openai import AsyncOpenAI, OpenAIError, Timeout
from openai.types.shared import Reasoning

from . import redact
from .tracing import local_tracing

BASE_URL = "LOGOS_AGENT_BASE_URL"
API_KEY = "LOGOS_AGENT_API_KEY"
MODEL = "LOGOS_AGENT_MODEL"
#: The critic's model, behind the same endpoint; it must differ from the assistant's.
CRITIC_MODEL = "LOGOS_AGENT_CRITIC_MODEL"
#: How hard the assistant and the critic think (``Reasoning.effort``); unset, ``DEFAULT_EFFORT``
#: is sent: a call that names no effort was measured to think longer than one asking ``high``.
REASONING_EFFORT = "LOGOS_AGENT_REASONING_EFFORT"
CRITIC_REASONING_EFFORT = "LOGOS_CRITIC_REASONING_EFFORT"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
#: ``chat`` (Chat Completions, the default) or ``responses`` (the Responses API, which keeps the
#: model's encrypted reasoning from one call to the next).
API = "LOGOS_AGENT_API"
APIS = ("chat", "responses")
#: What a Responses call asks back so its reasoning can be sent again: nothing is stored there.
ENCRYPTED_REASONING = "reasoning.encrypted_content"


#: How long the client waits before each retry of a failed model call, in seconds: an outage of
#: the provider of a few minutes passes without losing the turn. A wait the provider asks for
#: (``Retry-After``) is kept when it is longer.
RETRY_WAITS = (5.0, 15.0, 30.0, 60.0, 120.0)
MODEL_RETRIES = len(RETRY_WAITS)
#: How long one model call may stay silent before it is tried again. The longest of 4,518 live
#: calls took 109 seconds; the client's own 10 minutes left a hung call holding a live run.
MODEL_TIMEOUT = 240.0


class ConfigError(Exception):
    """A setting the agent needs is missing."""


@dataclass(frozen=True)
class AgentConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    critic_model: str | None = None
    reasoning_effort: str | None = DEFAULT_EFFORT
    critic_reasoning_effort: str | None = DEFAULT_EFFORT
    api: str = "chat"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AgentConfig:
        env = os.environ if env is None else env
        missing = [name for name in (BASE_URL, API_KEY, MODEL) if not env.get(name)]
        if missing:
            raise ConfigError(f"missing settings: {', '.join(missing)}")
        efforts = {
            n: env.get(n) or DEFAULT_EFFORT for n in (REASONING_EFFORT, CRITIC_REASONING_EFFORT)
        }
        wrong = [f"{n}={v}" for n, v in efforts.items() if v is not None and v not in EFFORTS]
        api = env.get(API) or "chat"
        if api not in APIS:
            wrong.append(f"{API}={api}")
        if wrong:
            raise ConfigError(
                f"unknown settings: {', '.join(wrong)} (efforts: {', '.join(EFFORTS)}; "
                f"APIs: {', '.join(APIS)})"
            )
        return cls(
            base_url=env[BASE_URL],
            model=env[MODEL],
            api_key=env[API_KEY],
            critic_model=env.get(CRITIC_MODEL) or None,
            reasoning_effort=efforts[REASONING_EFFORT],
            critic_reasoning_effort=efforts[CRITIC_REASONING_EFFORT],
            api=api,
        )

    def critic(self) -> AgentConfig | None:
        """The critic's settings: the same endpoint and API with ``critic_model`` and the
        critic's own effort; None when it is not set (the runtime also refuses a critic on the
        assistant's own model)."""
        if not self.critic_model:
            return None
        return AgentConfig(
            base_url=self.base_url,
            model=self.critic_model,
            api_key=self.api_key,
            reasoning_effort=self.critic_reasoning_effort,
            api=self.api,
        )

    def model_settings(self) -> ModelSettings | None:
        """What every call of this model sends besides its input: several tool calls allowed in
        one step (calls that do not depend on one another run in one model call, not one each),
        the effort when set, and on the Responses API no storing and the encrypted reasoning
        back."""
        settings: dict[str, object] = {"parallel_tool_calls": True}
        if self.reasoning_effort is not None:
            settings["reasoning"] = Reasoning(effort=self.reasoning_effort)  # type: ignore[arg-type]
        if self.api == "responses":
            settings["store"] = False
            settings["response_include"] = [ENCRYPTED_REASONING]
        return ModelSettings(**settings) if settings else None  # type: ignore[arg-type]


class _PatientOpenAI(AsyncOpenAI):
    """The SDK's client, retrying as it does (an error of the provider, no connection, a rate
    limit) but waiting ``RETRY_WAITS`` between tries: its own waits, at most 8 seconds, let a
    provider's outage of a minute end the turn."""

    def _calculate_retry_timeout(self, remaining_retries, options, response_headers=None):  # type: ignore[no-untyped-def]
        asked = super()._calculate_retry_timeout(remaining_retries, options, response_headers)
        done = max(options.get_max_retries(self.max_retries) - remaining_retries, 0)
        return max(asked, RETRY_WAITS[min(done, len(RETRY_WAITS) - 1)])


def client_of(config: AgentConfig, http_client: httpx.AsyncClient | None) -> AsyncOpenAI:
    redact.register(config.api_key, API_KEY)
    redact.install_log_scrubbing()
    local_tracing()
    # a network error or a rate limit is tried again by the client, spaced out, and costs no turn
    return _PatientOpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        http_client=http_client,
        max_retries=MODEL_RETRIES,
        timeout=Timeout(MODEL_TIMEOUT, connect=10.0),
    )


def build_model(
    config: AgentConfig, *, http_client: httpx.AsyncClient | None = None
) -> OpenAIChatCompletionsModel | OpenAIResponsesModel:
    """The model behind 9Router: Chat Completions, or the Responses API when ``config.api`` is
    ``responses`` (check first with ``ensure_api`` that the endpoint serves it). ``http_client``
    replaces the network, for a proxy or a recorded exchange. Its calls send
    ``config.model_settings()``, which the runtime takes."""
    client = client_of(config, http_client)
    if config.api == "responses":
        return OpenAIResponsesModel(model=config.model, openai_client=client)
    return OpenAIChatCompletionsModel(model=config.model, openai_client=client)


_SERVED: set[tuple[str, str]] = set()


async def ensure_api(config: AgentConfig, *, http_client: httpx.AsyncClient | None = None) -> None:
    """Refuse at once, with why, an endpoint that does not serve the API ``config`` asks for:
    on ``responses``, one small call of the Responses API (nothing stored), once per endpoint
    and model in this process. Chat Completions is not checked: it is what 9Router serves.
    Never falls back to ``chat``."""
    key = (config.base_url, config.model)
    if config.api != "responses" or key in _SERVED:
        return
    client = client_of(config, http_client).with_options(max_retries=0)
    try:
        await client.responses.create(
            model=config.model, input="ok", max_output_tokens=16, store=False
        )
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        raise ConfigError(
            f"{API}=responses but the endpoint does not serve the Responses API for "
            f"{config.model} (HTTP {status or type(error).__name__}); set {API}=chat"
        ) from error
    _SERVED.add(key)
