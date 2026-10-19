import logging

import pytest

from logos_engine.redact import install_log_scrubbing, register, scrub
from logos_engine.runtime import Settings, SettingsError


def test_settings_use_the_engine_key_prefix():
    env = {"MY_ENGINE_SERVICE_KEY": "k", "MY_ENGINE_PORT": "9001", "MY_ENGINE_RUNS_ROOT": "/tmp/r"}
    settings = Settings.from_env("my_engine", env)
    assert settings.port == 9001 and str(settings.runs_root).endswith("r")
    assert settings.service_key.get_secret_value() == "k"


def test_settings_need_a_service_key_and_valid_numbers():
    with pytest.raises(SettingsError, match="MY_ENGINE_SERVICE_KEY"):
        Settings.from_env("my_engine", {})
    with pytest.raises(SettingsError, match="port"):
        bad = {"MY_ENGINE_SERVICE_KEY": "k", "MY_ENGINE_PORT": "0"}
        Settings.from_env("my_engine", bad)


def test_registered_secrets_are_removed_from_text_and_log_records(caplog):
    register("super-secret-value")
    install_log_scrubbing()
    assert scrub("key=super-secret-value!") == "key=***!"
    with caplog.at_level(logging.WARNING):
        logging.getLogger("anything").warning("leak %s", "super-secret-value")
    assert "super-secret-value" not in caplog.text and "leak ***" in caplog.text


def test_env_settings_keep_only_infrastructure():
    assert set(Settings.model_fields) == {"service_key", "runs_root", "port"}
