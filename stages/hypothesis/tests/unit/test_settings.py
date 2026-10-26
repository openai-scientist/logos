import pytest
from pydantic import ValidationError

from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from logos_hypothesis.settings import HypothesisSettings


def test_defaults_are_the_deployed_values() -> None:
    s = HypothesisSettings()
    assert (s.min_relevance, s.min_quality, s.min_topic_score) == (0.7, 0.5, 5.0)
    assert (s.max_shortlist, s.min_hypotheses, s.max_hypotheses) == (20, 3, 6)
    assert (s.repair_rounds, s.concurrency) == (2, 4)
    assert s.literature_sources == ["openalex", "semantic_scholar", "arxiv"]
    assert s.literature_cache is True
    # the agents are off until a bench says otherwise
    assert (s.literature_scout, s.novelty_probe, s.literature_scout_max_add) == (False, False, 40)


def test_the_model_call_policy_is_not_a_setting() -> None:
    """Timeout, retries, temperature and max tokens come from ``ModelConfig.extra``."""
    assert not [name for name in HypothesisSettings.model_fields if name.startswith("llm_")]


def test_the_engine_parses_platform_settings_and_rejects_bad_ones() -> None:
    spec = build_spec(Kit())
    parsed = spec.parse_settings({"min_relevance": 0.9, "literature_sources": ["arxiv"]})
    assert parsed.min_relevance == 0.9 and parsed.literature_sources == ["arxiv"]
    with pytest.raises(ValueError, match="unknown settings"):
        spec.parse_settings({"min_relevence": 0.9})
    with pytest.raises(ValueError, match="invalid settings"):
        spec.parse_settings({"literature_sources": []})


def test_a_bad_value_is_rejected() -> None:
    with pytest.raises(ValidationError):
        HypothesisSettings(min_hypotheses=1)


def test_the_settings_schema_no_longer_declares_the_removed_debate_and_domain_keys() -> None:
    """The Platform drops saved overrides the schema does not declare, so an old admin edit of
    these keys cannot fail a run."""
    properties = build_spec(Kit()).settings_cls.model_json_schema()["properties"]
    assert not {"debate_rounds", "prompt_domain"} & set(properties)
