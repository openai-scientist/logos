"""The LLM client of a run, built from the model the Platform sent."""

from __future__ import annotations

from typing import Any

from logos_contract import ModelConfig
from logos_engine import ClientFactory

from logos_hypothesis.llm.metered import MeteredLLM
from logos_hypothesis.llm.models import LLMConfigError, LLMPort
from logos_hypothesis.llm.openai_compatible import OpenAICompatibleLLM
from logos_hypothesis.settings import HypothesisSettings


def build_llm(*, model: str, base_url: str, api_key: str, **options: Any) -> OpenAICompatibleLLM:
    """Create the client (raises :class:`LLMConfigError` when unusable). ``options`` are the
    transport settings: ``timeout_sec``, ``max_retries``, ``retry_base_delay``, ``temperature``,
    ``max_tokens``."""
    if not api_key:
        raise LLMConfigError("an API key is required; it comes with the run's model")
    return OpenAICompatibleLLM(base_url=base_url, api_key=api_key, model=model, **options)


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
        client = build_llm(
            model=model.model,
            base_url=model.base_url,
            api_key=key,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            retry_base_delay=settings.llm_retry_base_delay_sec,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        return MeteredLLM(client, usage, role.value)

    return build
