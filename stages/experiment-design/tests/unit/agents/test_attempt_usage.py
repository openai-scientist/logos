from types import SimpleNamespace

from logos_experiment_design.agents.tools import attempt_usage, journal_attempts
from logos_experiment_design.config import RunConfig
from tests.support.stores import store_for

KNOWN = {"tokens_in": 7, "tokens_out": 3}
UNKNOWN = {"tokens_in": None, "tokens_out": None}


def test_reported_usage_is_not_charged_again(tmp_path):
    cfg = RunConfig()
    assert attempt_usage(store_for(tmp_path), cfg, object(), KNOWN, None) == (10, None)
    assert cfg.budget.used == 0


def test_unknown_usage_is_charged_the_ceiling_and_recorded(tmp_path):
    store, cfg = store_for(tmp_path), RunConfig()
    assert attempt_usage(store, cfg, object(), UNKNOWN, 50) == (50, "ceiling")
    assert cfg.budget.used == 50
    last = [e for e in store.events() if e["kind"] == "activity"][-1]["data"]
    assert last["type"] == "experiment_design.usage.assumed" and last["payload"]["tokens"] == 50


def test_unknown_usage_without_a_ceiling_is_charged_the_request_max_tokens(tmp_path):
    cfg = RunConfig()
    llm = SimpleNamespace(cfg=SimpleNamespace(max_tokens=77))
    assert attempt_usage(store_for(tmp_path), cfg, llm, UNKNOWN, None) == (77, "max_tokens")
    assert cfg.budget.used == 77


def test_unreported_usage_is_charged_to_the_role_of_the_call(tmp_path):
    """Audit of live6: a timed-out review call was charged to the stage role."""
    cfg = RunConfig()
    llm = SimpleNamespace(cfg=SimpleNamespace(max_tokens=77))
    journal_attempts(store_for(tmp_path), cfg, llm, "skeptic:1:4:0", 1, [UNKNOWN], role="review")
    assert cfg.usage.snapshot().keys() == {"review"}
