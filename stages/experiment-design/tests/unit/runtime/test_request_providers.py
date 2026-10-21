import pytest
from logos_contract import ModelConfig
from logos_engine import ConfigError, LLMConfig, llm_config_from


def test_llm_config_from_request_model():
    base = LLMConfig(base_url="http://base", model="base-m", temperature=0.2)
    model = ModelConfig(
        provider="openai_compatible",
        base_url="http://x",
        model="m1",
        api_key="sk-x",
        extra={"temperature": 0.0, "max_tokens": 100, "ignored": 1},
    )
    cfg = llm_config_from(model, base)
    assert (cfg.base_url, cfg.model, cfg.temperature, cfg.max_tokens) == (
        "http://x",
        "m1",
        0.0,
        100,
    )
    assert "sk-x" not in cfg.model_dump_json()


def test_llm_config_rejects_a_model_without_base_url():
    model = ModelConfig(provider="openai_compatible", model="m")
    with pytest.raises(ConfigError, match="unsupported model provider"):
        llm_config_from(model, LLMConfig(base_url="h", model="b"))


def test_llm_config_rejects_invalid_overrides():
    model = ModelConfig(
        provider="openai_compatible", base_url="http://x", model="m", extra={"max_tokens": -1}
    )
    with pytest.raises(ConfigError, match="max_tokens"):
        llm_config_from(model, LLMConfig(base_url="h", model="b"))
