"""The LLM client of a run, built from the model the Platform sent."""

from __future__ import annotations

from typing import Any

import httpx
from logos_contract import ModelConfig
from logos_engine import ClientFactory, ConfigError, LLMConfig, UsageMeter, llm_config_from

from logos_hypothesis.llm.models import LLMConfigError
from logos_hypothesis.llm.openai_compatible import OpenAICompatibleLLM
from logos_hypothesis.settings import HypothesisSettings


def build_llm(
    *,
    model: str,
    base_url: str,
    api_key: str,
    transport: httpx.BaseTransport | None = None,
    usage: UsageMeter | None = None,
    role: str = "stage",
    **options: Any,
) -> OpenAICompatibleLLM:
    """Create the client (raises :class:`LLMConfigError` when unusable). ``options`` are
    ``LLMConfig`` fields: ``timeout_sec``, ``max_retries``, ``retry_base_delay``,
    ``retry_budget_sec``, ``temperature``, ``max_tokens``. With ``usage`` the engine client
    charges the run's meter under ``role``."""
    if not api_key:
        raise LLMConfigError("an API key is required; it comes with the run's model")
    cfg = LLMConfig(base_url=base_url, model=model, **options)
    return OpenAICompatibleLLM(cfg, api_key, transport=transport, usage=usage, role=role)


def client_factory() -> ClientFactory:
    """The engine's ``client_factory``: one client per role, built from the run's ModelConfig
    like the other engines (``llm_config_from``: the engine defaults, overridden by
    ``ModelConfig.extra``: ``timeout_sec``, ``max_retries``, ``temperature``, ``max_tokens``).

    The key exists only in the request of the run; no environment variable is read.
    """

    def build(
        role, model: ModelConfig, usage: UsageMeter, settings: HypothesisSettings
    ) -> OpenAICompatibleLLM:
        if model.provider != "openai_compatible":
            raise LLMConfigError("runs currently support only openai_compatible models")
        key = model.api_key.get_secret_value() if model.api_key else ""
        if not key:
            raise LLMConfigError(f"the {role.value} model API key is required")
        if not model.base_url:
            raise LLMConfigError(f"the {role.value} model base URL is required")
        base = LLMConfig(base_url="https://unset.invalid", model="unset")
        try:
            cfg = llm_config_from(model, base)
        except ConfigError as exc:
            raise LLMConfigError(str(exc)) from None
        return OpenAICompatibleLLM(cfg, key, usage=usage, role=role.value)

    return build
