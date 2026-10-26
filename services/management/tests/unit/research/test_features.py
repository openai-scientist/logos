from types import SimpleNamespace

import pytest

from management.core.config import Settings
from management.research.features import config_features

KEY = "k" * 40
FERNET = "dGVzdC1vbmx5LWNvbm5lY3Rpb24tc2VjcmV0LWtleSE="
ENGINE = {"base_url": "http://hypothesis:8000", "service_key": KEY}


def settings(**overrides):
    values = dict(
        engines={"hypothesis": ENGINE},
        pipelines={"default": [{"stage_key": "hypothesis", "engine": "hypothesis"}]},
        default_pipeline="default",
        dataset_pipeline="default",
        pi_service=ENGINE,
        runner_service_key=KEY,
        connection_secret_key=FERNET,
    )
    return Settings(_env_file=None, **(values | overrides))


def test_a_fully_configured_settings_object_has_every_config_feature_on():
    features = config_features(settings())
    assert [f.key for f in features] == [
        "research_engines",
        "ai_pi",
        "analysis_runner",
        "data_connections",
    ]
    assert all(f.state == "on" and f.reason is None and f.fix is None for f in features)


@pytest.mark.parametrize(
    ("missing", "key", "fix"),
    [
        ({"pi_service": None}, "ai_pi", "PI_SERVICE"),
        ({"runner_service_key": None}, "analysis_runner", "RUNNER_SERVICE_KEY"),
        ({"connection_secret_key": None}, "data_connections", "CONNECTION_SECRET_KEY"),
        ({"engines": {}, "pipelines": {}}, "research_engines", "ENGINES and PIPELINES"),
    ],
)
def test_each_missing_piece_turns_off_exactly_that_feature(missing, key, fix):
    off = [f for f in config_features(settings(**missing)) if f.state != "on"]
    assert [f.key for f in off] == [key]
    assert off[0].state == "off"
    assert off[0].reason
    assert fix in off[0].fix


def test_the_ai_pi_reason_names_what_waits():
    (pi,) = [f for f in config_features(settings(pi_service=None)) if f.key == "ai_pi"]
    assert pi.reason == (
        "The AI PI is not configured: stage outcomes wait for the researcher, "
        "and auto mode has nobody to decide."
    )


def test_config_features_reads_only_the_settings_object():
    bare = SimpleNamespace(
        engines={}, pi_service=None, runner_service_key=None, connection_secret_key=None
    )
    assert [f.state for f in config_features(bare)] == ["off"] * 4
