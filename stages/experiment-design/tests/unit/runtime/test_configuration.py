from pathlib import Path

import pytest
from logos_engine import TokenBudget, UsageMeter
from logos_engine.runtime import Settings, SettingsError

from logos_experiment_design.config import ExperimentDesignSettings, RunConfig
from logos_experiment_design.engine import build_spec


def test_defaults_match_run_config():
    settings = ExperimentDesignSettings()
    run = RunConfig()
    assert (settings.jev_max_calls, settings.task_max_turns) == (
        run.jev_max_calls,
        run.task_max_turns,
    )
    assert settings.task_max_tokens == run.task_max_tokens
    assert settings.jev_model is None and settings.retry_base_delay == 2.0


def test_engine_spec_merges_the_settings_with_the_stage_cap():
    spec = build_spec(Path("runs"))
    parsed = spec.parse_settings({"jev_max_calls": 3, "stage_max_tokens": 777})
    assert (parsed.jev_max_calls, parsed.stage_max_tokens) == (3, 777)
    assert parsed.task_max_turns == 12 and parsed.task_max_tokens == 120_000


@pytest.mark.parametrize("field", ["jev_max_calls", "task_max_turns", "task_max_tokens"])
def test_invalid_settings_rejected(field):
    with pytest.raises(ValueError):
        ExperimentDesignSettings(**{field: 0})


def test_env_settings_are_infra_only(monkeypatch, tmp_path):
    monkeypatch.setenv("EXPERIMENT_DESIGN_SERVICE_KEY", "service-key")
    monkeypatch.setenv("EXPERIMENT_DESIGN_RUNS_ROOT", str(tmp_path))
    settings = Settings.from_env("experiment_design")
    assert settings.runs_root == tmp_path
    assert not hasattr(settings, "stage_max_tokens")
    monkeypatch.delenv("EXPERIMENT_DESIGN_SERVICE_KEY")
    with pytest.raises(SettingsError, match="EXPERIMENT_DESIGN_SERVICE_KEY"):
        Settings.from_env("experiment_design")


def test_no_config_file_or_cli_remains():
    import importlib.util

    import logos_experiment_design.config as config

    assert not hasattr(config, "load_config")
    assert importlib.util.find_spec("logos_experiment_design.cli") is None
    assert importlib.util.find_spec("logos_experiment_design.api") is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("jev_max_calls", 0),
        ("task_max_tokens", 0),
        ("task_max_turns", 0),
        ("max_refinements", -1),
    ],
)
def test_invalid_budgets_rejected(field, value):
    with pytest.raises(ValueError):
        RunConfig(**{field: value})


def test_run_config_takes_run_settings_and_the_engine_cap():
    from types import SimpleNamespace

    from logos_experiment_design.workspace import _run_config

    usage = UsageMeter()
    ctx = SimpleNamespace(
        usage=usage,
        settings=ExperimentDesignSettings(jev_max_calls=3, task_max_turns=4, task_max_tokens=5000),
        budget=TokenBudget(900, name="stage"),
    )
    cfg = _run_config(ctx, max_refinements=1)
    assert (cfg.jev_max_calls, cfg.task_max_turns, cfg.task_max_tokens) == (3, 4, 5000)
    assert cfg.max_refinements == 1
    assert cfg.budget.limit == 900 and cfg.usage is usage
