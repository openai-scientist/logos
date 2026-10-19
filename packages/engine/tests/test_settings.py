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


def test_scrubbing_keeps_the_args_a_formatter_unpacks():
    # uvicorn's access formatter unpacks a 5-tuple and formats status_code with %d.
    register("super-secret-value")
    install_log_scrubbing()
    record = logging.getLogRecordFactory()(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("1.2.3.4:5", "GET", "/x?k=super-secret-value", "1.1", 200),
        None,
    )
    client, method, path, version, status = record.args
    assert (path, status) == ("/x?k=***", 200)
    assert record.getMessage() == '1.2.3.4:5 - "GET /x?k=*** HTTP/1.1" 200'


def test_env_settings_keep_only_infrastructure():
    assert set(Settings.model_fields) == {"service_key", "runs_root", "port"}
