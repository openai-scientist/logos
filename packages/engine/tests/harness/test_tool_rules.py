"""A tool's hard rules are written once: the description holds their words and the same list checks
the call; a violation comes back as an observation with the rule and the fix, and the
``agent.tool`` event carries the result of the check."""

from agent_support import Host, ScriptLLM, go, step
from pydantic import BaseModel

from logos_engine import MemoryLogStore, Tool
from logos_engine.harness.tool_rules import (
    ACCEPTED,
    ToolRule,
    accepted,
    describe,
    observation,
    violations,
)

NO_DIGIT = ToolRule(
    "the text holds no digit",
    lambda s: "it holds a digit" if any(c.isdigit() for c in s) else None,
    "write the number in words or leave it out",
)
SHORT = ToolRule(
    "the text has at most 10 characters",
    lambda s: f"{len(s)} characters" if len(s) > 10 else None,
    "cut the text",
)
RULES = (NO_DIGIT, SHORT)


class Say(BaseModel):
    text: str


def test_the_description_holds_every_rule_word_for_word():
    text = describe("Say something.", RULES)
    assert text.startswith("Say something.")
    assert all(f"- {rule.text}" in text for rule in RULES)
    assert "Example:" not in text
    assert describe("Say.", RULES, ["say(text='ok')"]).endswith("Example: say(text='ok')")


def test_a_subject_that_breaks_rules_gets_each_problem_rule_and_fix():
    assert violations(RULES, "fine") == []
    found = violations(RULES, "this has 1 digit")
    assert [rule for rule, _ in found] == [NO_DIGIT, SHORT]
    seen = observation(found)
    assert "it holds a digit" in seen["error"] and "16 characters" in seen["error"]
    assert NO_DIGIT.text in seen["check"] and SHORT.text in seen["check"]
    assert "cut the text" in seen["next"]
    assert accepted(stored=1) == {"ok": True, "check": ACCEPTED, "stored": 1}


async def test_the_tool_event_carries_the_result_of_the_check():
    def run(ctx, args: Say):
        found = violations(RULES, args.text)
        return observation(found) if found else accepted()

    tool = Tool("say", describe("Say.", RULES), Say, run)
    llm = ScriptLLM(
        [
            step(("say", {"text": "no 1"})),
            step(("say", {"text": "ok"})),
            step(("finish", {"answer": "x"})),
        ]
    )
    host = Host(llm, MemoryLogStore())
    await go(host, tools=[tool])
    checks = [
        p["check"] for kind, p in host.events if kind.endswith("agent.tool") and p["tool"] == "say"
    ]
    assert checks == [NO_DIGIT.text, ACCEPTED]
    refused = next(p for kind, p in host.events if kind.endswith("agent.tool"))
    assert refused["ok"] is False


def test_a_tool_schema_built_from_the_workspace_reaches_the_agent_task():
    from logos_contract.actions import ActionGroup, ActionType

    from logos_engine.harness.actions import ActionPipeline  # noqa: F401
    from logos_engine.harness.loop import HarnessTool, _wrapped

    shown = {"type": "object", "properties": {"finding": {"enum": ["a", "b"]}}}
    tool = Tool("say", "Say.", Say, lambda ctx, args: {})
    ht = HarnessTool(tool, "demo.say", schema=lambda ws: {**shown, "seen": ws})
    action = ActionType(name="demo.say", group=ActionGroup.object_drafting)
    wrapped = _wrapped(ht, action, pipeline=None, ws="the workspace")  # type: ignore[arg-type]
    assert wrapped.parameters["properties"]["finding"]["enum"] == ["a", "b"]
    assert wrapped.parameters["seen"] == "the workspace"
    assert _wrapped(HarnessTool(tool, "demo.say"), action, pipeline=None, ws="w").parameters is None  # type: ignore[arg-type]
