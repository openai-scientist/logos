"""exd specialists and structured calls follow the shared loop rules and the shared client."""

import hashlib
import json

import pytest
from logos_engine import ProviderUnavailable, Reply, ToolCall, Usage
from logos_engine import loop_rules as rules

from logos_experiment_design.agents.structured import structured_call
from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import AgentOutput, WorkflowError
from tests.support.stores import store_for


class Turns:
    """Scripted turns, each a list of (tool, args); records what every call was offered."""

    def __init__(self, turns, attempts=None):
        self.turns = iter(turns)
        self.offered = []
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

    def complete(self, messages, tools, **_):
        self.calls += 1
        error = ProviderUnavailable("model request failed: HTTP 503")
        error.attempts = [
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
        raise error


SUBMIT = ("submit", {"markdown": "Plan"})


@pytest.mark.parametrize("role", ["design", "skeptic"])
def test_provider_unavailable_propagates_from_run_specialist(tmp_path, role):
    store, llm = store_for(tmp_path), Down()
    with pytest.raises(ProviderUnavailable):
        run_specialist(role, store, llm, RunConfig(), {}, [])
    (log,) = (store.path / "agent-logs").glob("agent-*.log.jsonl")
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    (failed,) = [r for r in records if r["op"] == "call_failed"]  # logged before it propagates
    assert failed["attempts"] == 2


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


class Flaky:
    """One search per turn; the call number ``fail_at`` raises an outage the first time."""

    def __init__(self, fail_at, script=None, tag="q"):
        self.fail_at = fail_at
        self.tag = tag
        self.script = script
        self.calls = 0
        self.offered = []

    def complete(self, messages, tools, **_):
        self.calls += 1
        self.offered.append(json.loads(json.dumps(messages)))
        if self.calls == self.fail_at:
            raise ProviderUnavailable("model request failed: HTTP 503")
        if self.script is not None:
            return Reply(tool_calls=self.script(self.calls), usage=Usage(2, 3))
        call = ToolCall(
            id=f"c{self.calls}",
            name="search",
            arguments=json.dumps({"query": f"{self.tag}{self.calls}"}),
        )
        return Reply(tool_calls=(call,), usage=Usage(2, 3))


def test_an_outage_mid_specialist_resumes_the_same_conversation(tmp_path):
    store, cfg = store_for(tmp_path), RunConfig(task_max_turns=12)
    first = Flaky(fail_at=8)
    with pytest.raises(ProviderUnavailable):
        run_specialist("design", store, first, cfg, {"a": "x"}, [])
    assert first.calls == 8  # seven turns were answered
    second = Flaky(fail_at=0, tag="r")
    with pytest.raises(WorkflowError, match="turn allowance"):
        run_specialist("design", store, second, cfg, {"a": "x"}, [])
    # The rerun continues the earlier conversation and has 12 - 7 turns left.
    assert second.offered[0] == first.offered[7]
    assert len(second.offered[0]) > 2
    assert second.calls == 12 - 7


def test_a_resumed_validator_still_sees_the_refs_and_reads_from_before_the_pause(tmp_path):
    store = store_for(tmp_path)
    workspace = {"a": "first line of the plan\nsecond line of the plan"}
    span = "first line of the plan"
    ref = "document:" + hashlib.sha256(("a" + span).encode()).hexdigest()
    finding = {
        "id": "f1",
        "severity": "MINOR",
        "issue": "Issue",
        "consequence": "Consequence",
        "suggestion": "Suggestion",
        "evidence_refs": [ref],
    }

    def script(call):
        tools = {
            1: [("read", {"names": ["a"]}), ("source", {"name": "a", "span": span})],
            3: [("submit", {"markdown": "Review", "findings": [finding]})],
        }[call]
        return tuple(
            ToolCall(id=f"c{call}-{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(tools)
        )

    with pytest.raises(ProviderUnavailable):
        run_specialist("skeptic", store, Flaky(2, script), RunConfig(), workspace, ["a"])
    # The tools' own memory is gone; only the trace restored from the agent log is left.
    rerun = Flaky(0, lambda call: script(3))
    output = run_specialist("skeptic", store, rerun, RunConfig(), workspace, ["a"])
    assert rerun.calls == 1
    assert [f.evidence_refs for f in output.findings] == [[ref]]


class Options:
    """Keeps the call options the client received."""

    def __init__(self):
        self.options = []

    def complete(self, messages, tools, *, max_attempts=None, **_):
        self.options.append(max_attempts)
        call = ToolCall(id="s", name="submit", arguments=json.dumps({"markdown": "Plan"}))
        return Reply(tool_calls=(call,), usage=Usage(2, 3))


@pytest.mark.parametrize(("role", "expected"), [("skeptic", 2), ("design", 12)])
def test_a_reviewer_call_has_two_attempts_and_a_designer_the_task_allowance(
    tmp_path, role, expected
):
    llm = Options()
    run_specialist(role, store_for(tmp_path), llm, RunConfig(task_max_turns=12), {}, [])
    assert llm.options == [expected]


def test_context_clearing_is_a_setting_and_keeps_old_reads_recallable(tmp_path):
    from tests.support.providers import Scripted

    workspace = {n: f"{n} line\n" * 400 for n in ("a", "b", "c")}
    turns = [[("read", {"name": n})] for n in ("a", "b", "c")]
    turns += [[("submit", {"markdown": "Review"})]]
    llm = Scripted(turns)
    cfg = RunConfig(context_clear_over=500)
    output = run_specialist("skeptic", store_for(tmp_path), llm, cfg, workspace, [])
    assert output.markdown == "Review"
    assert "recall" in [t["function"]["name"] for t in llm.tools[0]]
    first_read = next(m for m in llm.inputs[-1] if m["role"] == "tool")
    assert json.loads(first_read["content"])["stored"] == "r1.0"  # turn 1's read left the prompt
    assert "a line" not in first_read["content"]


def test_context_clearing_is_off_by_default(tmp_path):
    from tests.support.providers import Scripted

    llm = Scripted([[("submit", {"markdown": "Review"})]])
    run_specialist("skeptic", store_for(tmp_path), llm, RunConfig(), {}, [])
    assert "recall" not in [t["function"]["name"] for t in llm.tools[0]]
