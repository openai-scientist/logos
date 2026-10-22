"""The journal records the tokens of each attempt; the engine client owns the usage policy
(``logos_engine.settle_attempts``, tested in packages/engine/tests/test_usage_policy.py)."""

from types import SimpleNamespace

from logos_experiment_design.agents.tools import journal_attempts
from tests.support.stores import store_for


def _responses(store):
    return [e["data"] for e in store.events() if e["kind"] == "provider.response"]


def test_reported_usage_is_journaled_without_a_bound(tmp_path):
    store = store_for(tmp_path)
    total = journal_attempts(store, object(), "t", 0, [{"tokens_in": 7, "tokens_out": 3}])
    (response,) = _responses(store)
    assert total == 10 and response["tokens"] == 10 and "usage_bound" not in response


def test_a_failed_attempt_is_journaled_at_the_ceiling_of_its_successful_retry(tmp_path):
    store = store_for(tmp_path)
    llm = SimpleNamespace(cfg=SimpleNamespace(max_tokens=50))
    attempts = [
        {"status": "error", "tokens_in": None, "tokens_out": None},
        {"status": "success", "tokens_in": 20, "tokens_out": 5},
    ]
    assert journal_attempts(store, llm, "t", 0, attempts) == 50 + 20 + 25
    first, second = _responses(store)
    assert (first["tokens"], first["usage_bound"]) == (70, "ceiling")
    assert second["tokens"] == 25 and "usage_bound" not in second


def test_unknown_usage_without_a_retry_is_journaled_at_max_tokens(tmp_path):
    store = store_for(tmp_path)
    llm = SimpleNamespace(cfg=SimpleNamespace(max_tokens=77))
    journal_attempts(
        store, llm, "t", 0, [{"status": "error", "tokens_in": None, "tokens_out": None}]
    )
    (response,) = _responses(store)
    assert (response["tokens"], response["usage_bound"]) == (77, "max_tokens")
