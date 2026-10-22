"""Specialists and structured calls run on the engine's one agent loop (``logos_engine.run_agent``)
and keep their own journal, evidence checks and reviewer rules."""

import asyncio
import json
from collections import Counter

import pytest
from logos_engine import LLMConfig, Reply, StageCapReached, TokenBudget, ToolCall, Usage
from logos_engine.provider import ProviderRejected

from logos_experiment_design.agents.structured import structured_call
from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import AgentOutput, ReviewerError, WorkflowError
from tests.support.providers import Scripted
from tests.support.stores import store_for


class FakeCtx:
    """The part of the engine's RunContext the agent loop uses."""

    engine_key = "experiment_design"

    def __init__(self, cfg):
        self.usage = cfg.usage
        self.budget = cfg.budget
        self.activities = []

    def emit(self, activity_type, payload, summary=None):
        self.activities.append(activity_type)

    def checkpoint(self):
        pass

    def _blocking(self, call):
        return asyncio.run(call)


def _events(store, kind):
    return [e["data"] for e in store.events() if e["kind"] == kind]


def test_a_specialist_runs_on_the_engine_agent_loop(tmp_path):
    cfg = RunConfig()
    ctx = FakeCtx(cfg)
    turns = [[("search", {"query": "plan"})], [("submit", {"markdown": "Plan"})]]
    output = run_specialist(
        "design", store_for(tmp_path), Scripted(turns), cfg, {"a": "plan text"}, [], ctx=ctx
    )
    assert output.markdown == "Plan"
    assert ctx.activities.count("experiment_design.agent.tool") == 2
    assert ctx.activities[-1] == "experiment_design.agent.done"


def test_a_step_rerun_replays_its_finished_specialists_under_the_same_keys(tmp_path):
    store = store_for(tmp_path)
    plans = [[("submit", {"markdown": "Plan A"})], [("submit", {"markdown": "Plan B"})]]
    first, calls = Scripted(plans), Counter()
    a = run_specialist("design", store, first, RunConfig(), {}, [], calls=calls)
    b = run_specialist("design", store, first, RunConfig(), {}, [], calls=calls)
    assert (a.markdown, b.markdown) == ("Plan A", "Plan B")  # the 2nd identical call is its own
    assert len(first.inputs) == 2

    again = Scripted([])  # the step runs again after a pause: a new step run counts from zero
    rerun = Counter()
    a2 = run_specialist("design", store, again, RunConfig(), {}, [], calls=rerun)
    b2 = run_specialist("design", store, again, RunConfig(), {}, [], calls=rerun)
    assert (a2.markdown, b2.markdown) == ("Plan A", "Plan B") and again.inputs == []


def test_tokens_are_charged_once_and_journaled(tmp_path):
    cfg, store = RunConfig(), store_for(tmp_path)
    run_specialist("design", store, Scripted([[("submit", {"markdown": "Plan"})]]), cfg, {}, [])
    assert cfg.budget.used == 5  # one scripted reply: 2 in, 3 out
    (response,) = _events(store, "provider.response")
    assert response["tokens"] == 5 and "usage_bound" not in response
    assert [e["turn"] for e in _events(store, "provider.attempt")] == [0]


class NoUsage:
    """A provider that reports no usage; calls are charged at the client's max_tokens."""

    cfg = LLMConfig(base_url="http://x", model="m", max_tokens=77)

    def complete(self, messages, tools, **_):
        call = ToolCall(id="s", name="submit", arguments=json.dumps({"markdown": "Plan"}))
        return Reply(tool_calls=(call,))


def test_unknown_usage_is_charged_once_at_max_tokens_and_says_so(tmp_path):
    """The agent loop charges the final reply and says so; the journal records the same bound."""
    cfg, store = RunConfig(), store_for(tmp_path)
    ctx = FakeCtx(cfg)
    run_specialist("design", store, NoUsage(), cfg, {}, [], ctx=ctx)
    assert cfg.budget.used == 77
    (response,) = _events(store, "provider.response")
    assert (response["tokens"], response["usage_bound"]) == (77, "max_tokens")
    assert ctx.activities.count("experiment_design.agent.usage_assumed") == 1


class Failing:
    cfg = LLMConfig(base_url="http://x", model="m")

    def __init__(self):
        self.calls = 0

    def complete(self, messages, tools, **_):
        self.calls += 1
        error = ProviderRejected("model request rejected: HTTP 400")
        error.attempts = [{"status": "error", "tokens_in": 0, "tokens_out": 0, "status_code": 400}]
        raise error


def test_a_failed_call_is_journaled_and_a_designer_gets_a_workflow_error(tmp_path):
    store = store_for(tmp_path)
    with pytest.raises(WorkflowError, match="Provider call failed") as raised:
        run_specialist("design", store, Failing(), RunConfig(), {}, [])
    assert "HTTP 400" in str(raised.value.__cause__)
    (response,) = _events(store, "provider.response")
    assert response["status_code"] == 400 and response["tokens"] == 0


def test_a_failed_call_gives_a_reviewer_a_reviewer_error(tmp_path):
    with pytest.raises(ReviewerError, match="Reviewer call failed after retry"):
        run_specialist("skeptic", store_for(tmp_path), Failing(), RunConfig(), {}, [])


def test_the_run_budget_exhausted_before_a_call_raises_without_calling(tmp_path):
    cfg = RunConfig(budget=TokenBudget(10, name="stage"))
    cfg.budget.charge(10)
    llm = Failing()
    with pytest.raises(StageCapReached):
        run_specialist("design", store_for(tmp_path), llm, cfg, {}, [])
    assert llm.calls == 0


def test_a_run_budget_passed_by_a_reply_stops_before_the_submit_is_read(tmp_path):
    cfg = RunConfig(budget=TokenBudget(4, name="stage"))  # one scripted turn costs 5
    with pytest.raises(StageCapReached):
        run_specialist(
            "design", store_for(tmp_path), Scripted([[("submit", {"markdown": "P"})]]), cfg, {}, []
        )


def test_three_contract_rejections_end_a_reviewer_with_a_reviewer_error(tmp_path):
    bad = ("submit", {"markdown": 5})
    with pytest.raises(ReviewerError, match="after two retries"):
        run_specialist("skeptic", store_for(tmp_path), Scripted([[bad]] * 3), RunConfig(), {}, [])


def test_a_designer_turn_allowance_without_a_submit_is_a_workflow_error(tmp_path):
    turns = [[("search", {"query": "a"})], [("search", {"query": "b"})]]
    with pytest.raises(WorkflowError, match="turn allowance"):
        run_specialist(
            "design",
            store_for(tmp_path),
            Scripted(turns),
            RunConfig(task_max_turns=2),
            {"a": "a b"},
            [],
        )


def test_a_tool_error_is_journaled_as_not_accepted(tmp_path):
    store = store_for(tmp_path)
    turns = [[("read", {"name": "missing"})], [("submit", {"markdown": "Plan"})]]
    run_specialist("design", store, Scripted(turns), RunConfig(), {"a": "x"}, [])
    (failed,) = [e for e in _events(store, "tool.result") if e["tool"] == "read"]
    assert failed["result"]["accepted"] is False and "Unknown document" in failed["result"]["error"]


def test_a_read_is_sent_whole_and_a_search_is_capped(tmp_path):
    """A read has its own line caps; the engine's result cap must not cut it."""
    workspace = {"big": "\n".join("x" * 300 for _ in range(100))}
    provider = Scripted(
        [[("read", {"name": "big", "max_lines": 100})], [("submit", {"markdown": "P"})]]
    )
    run_specialist("skeptic", store_for(tmp_path), provider, RunConfig(), workspace, [])
    (result,) = [m for m in provider.inputs[1] if m["role"] == "tool"]
    assert "truncated" not in result["content"] and len(result["content"]) > 30_000


# -- structured_call ---------------------------------------------------------------------------


class Structured:
    """Replies in order; each is a list of (tool, arguments) or an exception to raise."""

    cfg = LLMConfig(base_url="http://x", model="m")

    def __init__(self, replies):
        self.replies = iter(replies)
        self.inputs = []

    def complete(self, messages, tools, **_):
        self.inputs.append(list(messages))
        step = next(self.replies)
        calls = tuple(
            ToolCall(id=f"c{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(step)
        )
        return Reply(tool_calls=calls, usage=Usage(2, 3))


def test_a_structured_call_repairs_once_and_journals_each_attempt(tmp_path):
    store, llm = store_for(tmp_path), Structured([[("nope", {})], [("submit", {"markdown": "Ok"})]])
    result = structured_call(store, llm, RunConfig(), "indexer", {}, AgentOutput)
    assert result.markdown == "Ok"
    assert [e["tokens"] for e in _events(store, "provider.response")] == [5, 5]
    (accepted,) = _events(store, "structured.accepted")
    assert accepted["role"] == "indexer"
    assert "Invalid submission" in llm.inputs[1][-1]["content"]


def test_a_structured_call_gives_up_after_one_repair(tmp_path):
    llm = Structured([[("submit", {"markdown": 1})], [("submit", {"markdown": 2})]])
    with pytest.raises(WorkflowError, match="after one retry"):
        structured_call(store_for(tmp_path), llm, RunConfig(), "indexer", {}, AgentOutput)
    assert len(llm.inputs) == 2


def test_a_structured_call_past_its_token_ceiling_raises(tmp_path):
    llm = Structured([[("submit", {"markdown": "Ok"})]])
    with pytest.raises(WorkflowError, match="budget exceeded"):
        structured_call(
            store_for(tmp_path), llm, RunConfig(task_max_tokens=4), "indexer", {}, AgentOutput
        )
