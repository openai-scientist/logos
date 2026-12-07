"""Where the model is: 9Router's OpenAI-compatible endpoint, read from the environment.

The key goes into the HTTP client and the log scrubber, nowhere else: its ``repr`` is hidden, and
the SDK's tracing stays in this process (``tracing.local_tracing``): nothing is sent to OpenAI.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import httpx
from agents import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from . import redact
from .tracing import local_tracing

BASE_URL = "LOGOS_AGENT_BASE_URL"
API_KEY = "LOGOS_AGENT_API_KEY"
MODEL = "LOGOS_AGENT_MODEL"
#: The critic's model, behind the same endpoint; it must differ from the assistant's.
CRITIC_MODEL = "LOGOS_AGENT_CRITIC_MODEL"


MODEL_RETRIES = 5


class ConfigError(Exception):
    """A setting the agent needs is missing."""


@dataclass(frozen=True)
class AgentConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    critic_model: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AgentConfig:
        env = os.environ if env is None else env
        missing = [name for name in (BASE_URL, API_KEY, MODEL) if not env.get(name)]
        if missing:
            raise ConfigError(f"missing settings: {', '.join(missing)}")
        return cls(
            base_url=env[BASE_URL],
            model=env[MODEL],
            api_key=env[API_KEY],
            critic_model=env.get(CRITIC_MODEL) or None,
        )

    def critic(self) -> AgentConfig | None:
        """The critic's settings: the same endpoint with ``critic_model``; None when it is not
        set (the runtime also refuses a critic on the assistant's own model)."""
        if not self.critic_model:
            return None
        return AgentConfig(base_url=self.base_url, model=self.critic_model, api_key=self.api_key)


def build_model(
    config: AgentConfig, *, http_client: httpx.AsyncClient | None = None
) -> OpenAIChatCompletionsModel:
    """The chat-completions model behind 9Router (not the Responses API, which 9Router may not
    serve). ``http_client`` replaces the network, for a proxy or a recorded exchange."""
    redact.register(config.api_key, API_KEY)
    redact.install_log_scrubbing()
    local_tracing()
    # a network error or a rate limit is tried again by the client, spaced out, and costs no turn
    client = AsyncOpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        http_client=http_client,
        max_retries=MODEL_RETRIES,
    )
    return OpenAIChatCompletionsModel(model=config.model, openai_client=client)
