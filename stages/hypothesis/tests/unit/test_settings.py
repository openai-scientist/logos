import pytest
from pydantic import ValidationError

from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from logos_hypothesis.settings import HypothesisSettings


def test_defaults_are_the_deployed_values() -> None:
    s = HypothesisSettings()
    assert (s.saturation_k, s.min_screened, s.max_search_rounds) == (2, 20, 3)
    assert (s.screening_dual_limit, s.screening_kappa_target, s.screening_batch) == (300, 0.8, 10)
    assert (s.max_screened_per_round, s.screening_concurrency) == (200, 4)
    assert s.literature_sources == ["openalex", "crossref", "semantic_scholar", "arxiv"]
    assert s.literature_cache is True


def test_the_engine_parses_platform_settings_and_rejects_bad_ones() -> None:
    spec = build_spec(Kit())
    parsed = spec.parse_settings({"saturation_k": 3, "literature_sources": ["arxiv"]})
    assert parsed.saturation_k == 3 and parsed.literature_sources == ["arxiv"]
    with pytest.raises(ValueError, match="unknown settings"):
        spec.parse_settings({"saturation_kk": 3})
    with pytest.raises(ValueError, match="invalid settings"):
        spec.parse_settings({"literature_sources": []})


def test_a_bad_value_is_rejected() -> None:
    with pytest.raises(ValidationError):
        HypothesisSettings(saturation_k=0)
