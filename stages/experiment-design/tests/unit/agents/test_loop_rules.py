"""exd specialists and structured calls follow the shared loop rules and the shared client."""

import json

import pytest
from logos_engine import ProviderUnavailable, Reply, ToolCall, Usage
from logos_engine import loop_rules as rules

from logos_experiment_design.agents.structured import structured_call
from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import AgentOutput
from tests.support.stores import store_for


class Turns:
    """Scripted turns, each a list of (tool, args); records what every call was offered."""

    def __init__(self, turns, attempts=None):
        self.turns = iter(turns)
        self.offered = []
        self.last_attempts = []
        self._attempts = attempts

    def complete(self, messages, tools, *, tool_choice="required", **_):
        self.offered.append(
            {
                "tools": [t["function"]["name"] for t in tools],
                "tool_choice": tool_choice,
                "messages": json.loads(json.dumps(messages)),
            }
        )
        calls = tuple(
            ToolCall(id=f"c{len(self.offered)}-{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(next(self.turns))
        )
        return Reply(tool_calls=calls, usage=Usage(2, 3))


class Down:
    """A provider outage that outlasted the shared retries, after two failed attempts."""

    def __init__(self):
        self.calls = 0
        self.last_attempts = []

    def complete(self, messages, tools, **_):
        self.calls += 1
        self.last_attempts = [
            {
                "status": "error",
                "tokens_in": 0,
                "tokens_out": 0,
                "tokens_cached": 0,
                "content": None,
                "tool_calls": [],
                "error_type": "HTTPStatusError",
                "status_code": 503,
            }
        ] * 2
        raise ProviderUnavailable("model request failed: HTTP 503")


SUBMIT = ("submit", {"markdown": "Plan"})


@pytest.mark.parametrize("role", ["design", "skeptic"])
def test_provider_unavailable_propagates_from_run_specialist(tmp_path, role):
    store, llm = store_for(tmp_path), Down()
    with pytest.raises(ProviderUnavailable):
        run_specialist(role, store, llm, RunConfig(), {}, [])
    attempts = [e["data"] for e in store.events() if e["kind"] == "provider.response"]
    assert [a["status_code"] for a in attempts] == [503, 503]  # journaled before it propagates


def test_provider_unavailable_propagates_from_structured_call(tmp_path):
    with pytest.raises(ProviderUnavailable):
        structured_call(store_for(tmp_path), Down(), RunConfig(), "indexer", {}, AgentOutput)


def test_final_turn_offers_only_submit_with_forced_choice(tmp_path):
    llm = Turns([[("search", {"query": "plan"})], [SUBMIT]])
    cfg = RunConfig(task_max_turns=2)
    run_specialist("design", store_for(tmp_path), llm, cfg, {"a": "plan text"}, [])
    first, last = llm.offered
    assert "search" in first["tools"] and first["tool_choice"] == "required"
    assert last["tools"] == ["submit"]
    assert last["tool_choice"] == rules.forced_choice("submit")
    assert last["messages"][-1] == rules.final_notice("submit")


def test_final_turn_comes_from_the_token_budget(tmp_path):
    llm = Turns([[SUBMIT]])
    cfg = RunConfig(task_max_tokens=100)  # the prompt plus a reply cannot fit
    run_specialist("design", store_for(tmp_path), llm, cfg, {}, [])
    assert llm.offered[0]["tools"] == ["submit"]


def test_reviewer_final_turn_has_no_check_tool(tmp_path):
    llm = Turns([[("search", {"query": "plan"})], [SUBMIT]])
    cfg = RunConfig(task_max_turns=2)
    run_specialist("skeptic", store_for(tmp_path), llm, cfg, {"a": "plan text"}, [])
    first, last = llm.offered
    assert "check" in first["tools"]
    assert last["tools"] == ["submit"] and last["tool_choice"] == rules.forced_choice("submit")


def test_a_reviewer_past_its_turns_still_ends_incomplete(tmp_path):
    llm = Turns([[("search", {"query": "plan"})], [("search", {"query": "other"})]])
    cfg = RunConfig(task_max_turns=2)
    output = run_specialist("skeptic", store_for(tmp_path), llm, cfg, {"a": "plan"}, [])
    assert [f.severity for f in output.findings] == ["MAJOR"]
    assert output.findings[0].id == "review-incomplete"


def test_identical_search_is_answered_with_a_pointer(tmp_path):
    search = ("search", {"query": "plan", "max_hits": 3})
    llm = Turns([[search], [("search", {"max_hits": 3, "query": "plan"})], [SUBMIT]])
    run_specialist("design", store_for(tmp_path), llm, RunConfig(), {"a": "plan text"}, [])
    results = [m for m in llm.offered[2]["messages"] if m["role"] == "tool"]
    assert json.loads(results[0]["content"])["hits"]
    assert json.loads(results[1]["content"]) == rules.CallMemo.pointer(1)


def test_long_tool_result_is_capped(tmp_path):
    workspace = {"big": "\n".join("x" * 300 for _ in range(100))}
    llm = Turns([[("search", {"query": "x", "max_hits": 100})], [SUBMIT]])
    run_specialist("design", store_for(tmp_path), llm, RunConfig(), workspace, [])
    (result,) = [m for m in llm.offered[1]["messages"] if m["role"] == "tool"]
    assert len(result["content"]) <= rules.MAX_RESULT_CHARS + 100
    assert "truncated" in result["content"]


def test_resume_counts_earlier_attempt_tokens(tmp_path):
    store = store_for(tmp_path)
    cfg = RunConfig(task_max_tokens=80)

    class Charged(Down):
        """The first run: two failed attempts that reported 40 tokens each."""

        def complete(self, messages, tools, **_):
            try:
                super().complete(messages, tools)
            finally:
                for attempt in self.last_attempts:
                    attempt.update(tokens_in=30, tokens_out=10)

    with pytest.raises(ProviderUnavailable):
        run_specialist("skeptic", store, Charged(), cfg, {}, [])
    # After the pause the task resumes with 80 tokens spent: the reviewer ends incomplete
    # without a new call.
    after = Down()
    output = run_specialist("skeptic", store, after, cfg, {}, [])
    assert after.calls == 0
    assert output.findings[0].id == "review-incomplete"
