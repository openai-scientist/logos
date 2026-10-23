"""Specialists and structured calls run on the engine's agent harness (``run_agent``, ``run_call``):
the agent log is their record; the specialist keeps its evidence checks and reviewer rules."""

import asyncio
import json

import pytest
from logos_engine import (
    DirectoryLogStore,
    LLMConfig,
    Reply,
    StageCapReached,
    StandaloneHost,
    TokenBudget,
    ToolCall,
    Usage,
)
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


def _logs(store):
    """The records of each agent log of the run folder, by log file name."""
    return {
        path.name: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for path in sorted((store.path / "agent-logs").glob("agent-*.log.jsonl"))
    }


def _host(store, llm, cfg):
    """One host is one step run: it numbers repeats of a log key."""
    return StandaloneHost(
        llm,
        budget=cfg.budget,
        usage=cfg.usage,
        engine_key="experiment_design",
        logs=DirectoryLogStore(store.path / "agent-logs"),
    )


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


def test_identical_specialist_calls_of_a_step_run_get_their_own_logs_and_replay_on_a_rerun(
    tmp_path,
):
    store, cfg = store_for(tmp_path), RunConfig()
    plans = [[("submit", {"markdown": "Plan A"})], [("submit", {"markdown": "Plan B"})]]
    first = Scripted(plans)
    host = _host(store, first, cfg)
    a = run_specialist("design", store, first, cfg, {}, [], ctx=host)
    b = run_specialist("design", store, first, cfg, {}, [], ctx=host)
    assert (a.markdown, b.markdown) == ("Plan A", "Plan B")
    assert len(first.inputs) == 2 and len(_logs(store)) == 2

    again = Scripted([])  # the step runs again after a pause: a new host counts from the start
    rerun = _host(store, again, cfg)
    a2 = run_specialist("design", store, again, cfg, {}, [], ctx=rerun)
    b2 = run_specialist("design", store, again, cfg, {}, [], ctx=rerun)
    assert (a2.markdown, b2.markdown) == ("Plan A", "Plan B") and again.inputs == []


def test_tokens_are_charged_once_and_logged(tmp_path):
    cfg, store = RunConfig(), store_for(tmp_path)
    run_specialist("design", store, Scripted([[("submit", {"markdown": "Plan"})]]), cfg, {}, [])
    assert cfg.budget.used == 5  # one scripted reply: 2 in, 3 out
    (records,) = _logs(store).values()
    (chat,) = [r for r in records if r["op"] == "chat"]
    assert chat["charged"] == 5 and chat["usage"]["prompt"] == 2


class NoUsage:
    """A provider that reports no usage; calls are charged at the client's max_tokens."""

    cfg = LLMConfig(base_url="http://x", model="m", max_tokens=77)

    def complete(self, messages, tools, **_):
        call = ToolCall(id="s", name="submit", arguments=json.dumps({"markdown": "Plan"}))
        return Reply(tool_calls=(call,))


def test_unknown_usage_is_charged_once_at_max_tokens_and_says_so(tmp_path):
    """The agent loop charges the final reply and says so."""
    cfg, store = RunConfig(), store_for(tmp_path)
    ctx = FakeCtx(cfg)
    run_specialist("design", store, NoUsage(), cfg, {}, [], ctx=ctx)
    assert cfg.budget.used == 77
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


def test_a_failed_call_is_logged_and_a_designer_gets_a_workflow_error(tmp_path):
    store = store_for(tmp_path)
    with pytest.raises(WorkflowError, match="Provider call failed") as raised:
        run_specialist("design", store, Failing(), RunConfig(), {}, [])
    assert "HTTP 400" in str(raised.value.__cause__)
    (records,) = _logs(store).values()
    (failed,) = [r for r in records if r["op"] == "call_failed"]
    assert "HTTP 400" in failed["error"] and failed["charged"] == 0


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


def test_a_tool_error_reaches_the_model_as_not_accepted(tmp_path):
    provider = Scripted([[("read", {"name": "missing"})], [("submit", {"markdown": "Plan"})]])
    run_specialist("design", store_for(tmp_path), provider, RunConfig(), {"a": "x"}, [])
    (result,) = [m for m in provider.inputs[1] if m["role"] == "tool"]
    failed = json.loads(result["content"])
    assert failed["accepted"] is False and "Unknown document" in failed["error"]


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


def test_a_structured_call_repairs_once_and_charges_each_attempt(tmp_path):
    cfg = RunConfig()
    llm = Structured([[("nope", {})], [("submit", {"markdown": "Ok"})]])
    result = structured_call(store_for(tmp_path), llm, cfg, "indexer", {}, AgentOutput)
    assert result.markdown == "Ok"
    assert cfg.budget.used == 10 and len(llm.inputs) == 2


def test_the_repair_turn_carries_the_models_answer_and_the_problems(tmp_path):
    llm = Structured([[("submit", {"markdown": 1})], [("submit", {"markdown": "Ok"})]])
    structured_call(store_for(tmp_path), llm, RunConfig(), "indexer", {}, AgentOutput)
    first, repair = llm.inputs
    assert repair[: len(first)] == first
    answer, problems = repair[len(first) :]
    assert answer["role"] == "assistant"
    assert answer["tool_calls"][0]["function"]["arguments"] == json.dumps({"markdown": 1})
    assert problems["role"] == "tool" and "markdown" in problems["content"]


def test_a_structured_call_rerun_returns_the_logged_answer_without_calling(tmp_path):
    store, cfg = store_for(tmp_path), RunConfig()
    llm = Structured([[("submit", {"markdown": "Ok"})]])
    ctx = _host(store, llm, cfg)
    first = structured_call(store, llm, cfg, "indexer", {"x": 1}, AgentOutput, ctx=ctx)
    again = Structured([])  # a step rerun after a pause: a new host over the same logs
    ctx = _host(store, again, cfg)
    second = structured_call(store, again, cfg, "indexer", {"x": 1}, AgentOutput, ctx=ctx)
    assert first == second and again.inputs == []
    assert len(_logs(store)) == 1


def test_a_structured_call_gives_up_after_one_repair(tmp_path):
    llm = Structured([[("submit", {"markdown": 1})], [("submit", {"markdown": 2})]])
    with pytest.raises(WorkflowError, match="after one retry"):
        structured_call(store_for(tmp_path), llm, RunConfig(), "indexer", {}, AgentOutput)
    assert len(llm.inputs) == 2


def test_a_structured_call_past_its_token_ceiling_before_a_repair_raises(tmp_path):
    llm = Structured([[("submit", {"markdown": 1})], [("submit", {"markdown": "Ok"})]])
    with pytest.raises(WorkflowError, match="budget exceeded"):
        structured_call(
            store_for(tmp_path), llm, RunConfig(task_max_tokens=4), "indexer", {}, AgentOutput
        )


def test_a_structured_provider_failure_is_a_workflow_error(tmp_path):
    with pytest.raises(WorkflowError, match="Provider call failed") as raised:
        structured_call(store_for(tmp_path), Failing(), RunConfig(), "indexer", {}, AgentOutput)
    assert "HTTP 400" in str(raised.value.__cause__)
