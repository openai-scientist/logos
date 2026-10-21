"""The LLM client of a run, built from the model the Platform sent."""

from __future__ import annotations

from typing import Any

import httpx
from logos_contract import ModelConfig
from logos_engine import ClientFactory, LLMConfig

from logos_hypothesis.llm.metered import MeteredLLM
from logos_hypothesis.llm.models import LLMConfigError, LLMPort
from logos_hypothesis.llm.openai_compatible import OpenAICompatibleLLM
from logos_hypothesis.settings import HypothesisSettings

_MAX_RETRY_BUDGET_SEC = 300.0


def llm_config_for(model: ModelConfig, settings: HypothesisSettings) -> LLMConfig:
    """The shared client's settings from the run's model and the admin knobs. The retry budget is
    the longest total wait the old exponential backoff allowed, at most five minutes."""
    base = settings.llm_retry_base_delay_sec
    budget = sum(min(base * 2**n, _MAX_RETRY_BUDGET_SEC) for n in range(settings.llm_max_retries))
    return LLMConfig(
        base_url=model.base_url or "",
        model=model.model,
        timeout_sec=settings.llm_timeout_sec,
        max_retries=settings.llm_max_retries,
        retry_base_delay=base,
        retry_budget_sec=min(budget, _MAX_RETRY_BUDGET_SEC),
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def build_llm(
    *,
    model: str,
    base_url: str,
    api_key: str,
    transport: httpx.BaseTransport | None = None,
    **options: Any,
) -> OpenAICompatibleLLM:
    """Create the client (raises :class:`LLMConfigError` when unusable). ``options`` are
    ``LLMConfig`` fields: ``timeout_sec``, ``max_retries``, ``retry_base_delay``,
    ``retry_budget_sec``, ``temperature``, ``max_tokens``."""
    if not api_key:
        raise LLMConfigError("an API key is required; it comes with the run's model")
    cfg = LLMConfig(base_url=base_url, model=model, **options)
    return OpenAICompatibleLLM(cfg, api_key, transport=transport)


def client_factory() -> ClientFactory:
    """The engine's ``client_factory``: one client per role, built from the run's ModelConfig
    and the run's settings (timeout, retries, temperature, max tokens).

    The key exists only in the request of the run; no environment variable is read.
    """

    def build(role, model: ModelConfig, usage, settings: HypothesisSettings) -> LLMPort:
        if model.provider != "openai_compatible":
            raise LLMConfigError("runs currently support only openai_compatible models")
        key = model.api_key.get_secret_value() if model.api_key else ""
        if not key:
            raise LLMConfigError(f"the {role.value} model API key is required")
        if not model.base_url:
            raise LLMConfigError(f"the {role.value} model base URL is required")
        client = OpenAICompatibleLLM(llm_config_for(model, settings), key)
        return MeteredLLM(client, usage, role.value)

    return build
