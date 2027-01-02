"""A toy stage for the harness tests: one contract item (a greeting that starts with Hello), tools
that set it, one pinned action, and a scripted host for tests that call ``work`` directly."""

import json
import threading
from dataclasses import replace
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.base import ContractModel, Severity
from pydantic import BaseModel

from logos_engine import Tool, UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.context import Answer, AskOption
from logos_engine.harness import (
    Actor,
    CheckResult,
    ContractItem,
    HarnessFinding,
    HarnessSettings,
    HarnessSpec,
    HarnessTool,
    Reviewer,
    Verification,
    Workspace,
    current_workspace,
)
from logos_engine.harness.review import Revision
from logos_engine.host import claim
from logos_engine.testing import tool_reply
from logos_engine.testing.gate import answered

SET_GREETING = ActionType(name="toy.set_greeting", group=ActionGroup.read_compute)
SELECT_SET = ActionType(name="toy.select_set", group=ActionGroup.pinned)


class GreetingArgs(BaseModel):
    text: str


class SelectArgs(BaseModel):
    ids: list[str] = []


class Report(ContractModel):
    greeting: str


def _set_greeting(ctx: Any, args: GreetingArgs) -> dict[str, Any]:
    current_workspace().put("greeting", {"text": args.text}, Actor.agent)
    return {"ok": True}


def _select_set(ctx: Any, args: SelectArgs) -> dict[str, Any]:
    current_workspace().put("selection", {"ids": args.ids}, Actor.agent)
    return {"ok": True}


set_greeting_tool = Tool("set_greeting", "Set the greeting text.", GreetingArgs, _set_greeting)
select_set_tool = Tool("select_set", "Select a set of ids.", SelectArgs, _select_set)


def _check_greeting(ws: Workspace) -> CheckResult:
    greeting = ws.get("greeting")
    if greeting is None:
        return CheckResult(False, "greeting is missing")
    if not greeting["text"].startswith("Hello"):
        return CheckResult(False, "greeting must start with Hello")
    return CheckResult(True)


def _hello_from_code(ctx: Any, ws: Workspace) -> None:
    ws.put("greeting", {"text": "Hello from code"}, Actor.code)


def _build(ws: Workspace) -> Report:
    """The hand-off is built even when an item is still open, so it reads the workspace loosely."""
    greeting = ws.get("greeting")
    return Report(greeting=greeting["text"] if greeting else "")


PROMPT = (
    "You repair one contract item at a time with the tools. Fix the greeting: call set_greeting "
    "with a text that starts with Hello. Then call finish."
)
PINNED_PROMPT = PROMPT + ' In the same turn also call select_set with ids ["a"].'

TOY = HarnessSpec(
    engine_key="toy",
    version="1",
    contract=[ContractItem("greeting", "greeting", _check_greeting, boundary="S4")],
    prelude=[],
    tools=[HarnessTool(set_greeting_tool, SET_GREETING.name)],
    actions={SET_GREETING.name: SET_GREETING},
    guards=[],
    reviewers=[],
    system_prompt=PROMPT,
    handoff=("report.json", "toy.report/v1"),
    build_handoff=_build,
)
TOY_SPEC_PRELUDE_ONLY = replace(TOY, prelude=[_hello_from_code], tools=[])
TOY_WITH_PINNED = replace(
    TOY,
    tools=[*TOY.tools, HarnessTool(select_set_tool, SELECT_SET.name)],
    actions={**TOY.actions, SELECT_SET.name: SELECT_SET},
    system_prompt=PINNED_PROMPT,
)


# -- a reviewer that wants the greeting changed once --------------------------------------------


async def _review(ctx: Any, obj: Any) -> list[HarnessFinding]:
    if obj["text"] != "Hello world":
        return []
    return [
        HarnessFinding(
            category="wording",
            severity=Severity.blocking,
            anchor="greeting.text",
            evidence="the text is the default one",
            failure_scenario="a reader sees no sign the greeting was chosen",
            fix="say hello again",
        )
    ]


async def _verify(ctx: Any, finding: HarnessFinding) -> Verification:
    return Verification.confirmed


async def _fix(ctx: Any, ws: Workspace, findings: list[HarnessFinding]) -> Revision:
    ws.put("greeting", {"text": "Hello again"}, Actor.agent)
    return Revision(frozenset({"text"}))


TOY_WITH_REVIEW = replace(
    TOY,
    reviewers=[Reviewer("wording", frozenset({"wording"}), _review, _verify)],
    review_object="greeting",
    fix=_fix,
)


def _check_review(ws: Workspace) -> CheckResult:
    review = ws.get("review")
    if review is None:
        return CheckResult(True, "the review runs after the work", not_applicable=True)
    left = [risk["anchor"] for risk in review["known_risks"]]
    return CheckResult(not left, "open after review: " + ", ".join(left))


async def _review_from_workspace(ctx: Any, obj: Any) -> list[HarnessFinding]:
    return await _review(ctx, current_workspace().get("greeting"))


async def _fail_to_fix(ctx: Any, ws: Workspace, findings: list[HarnessFinding]) -> Revision:
    ws.put("greeting", {"text": "Hello world"}, Actor.agent)
    return Revision(frozenset({"text"}))


def judged_review(fix: Any) -> HarnessSpec:
    """A toy whose reviewer reads the bound workspace and whose contract judges the review."""
    return replace(
        TOY_WITH_REVIEW,
        contract=[*TOY.contract, ContractItem("review", "review.known_risks", _check_review)],
        reviewers=[Reviewer("wording", frozenset({"wording"}), _review_from_workspace, _verify)],
        fix=fix,
    )


TOY_REVIEW_LEFT_OPEN = judged_review(_fail_to_fix)


def published(h) -> tuple[list[str], dict]:
    """The gaps and the body of the primary artifact the Platform received."""
    meta, content = next(a for a in h.platform.artifacts.values() if a[0].primary)
    return meta.metadata["gaps"], json.loads(content)


def review_complete(h) -> bool | None:
    """The ``review_complete`` flag the Platform received with the primary artifact."""
    meta, _ = next(a for a in h.platform.artifacts.values() if a[0].primary)
    return meta.metadata["review_complete"]


# -- scripted model replies -----------------------------------------------------------------------

FINISH = ("finish", {"note": "done"})
GOOD_REPLIES: list[Reply] = [
    tool_reply(("set_greeting", {"text": "Hello world"})),
    tool_reply(FINISH),
]
PINNED_REPLIES: list[Reply] = [
    tool_reply(("set_greeting", {"text": "Hello world"}), ("select_set", {"ids": ["a"]})),
    tool_reply(FINISH),
]
STUBBORN_REPLIES: list[Reply] = [tool_reply(FINISH)]  # the last reply repeats
GIVE_UP_REPLIES: list[Reply] = [
    tool_reply(("cannot_repair", {"reason": "no tool can write a greeting in this language"})),
    tool_reply(FINISH),
]


class ScriptedLLM:
    """Answers from a script; the last reply repeats. ``calls`` counts the model calls."""

    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0
        self.sent: list[tuple[list[dict[str, Any]], list[str]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        names = [t.get("function", t).get("name", "") for t in tools]
        self.sent.append((json.loads(json.dumps(messages, default=str)), names))
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


class ToyCtx:
    """What ``work`` and the agent loop use from a run context, with a scripted model."""

    engine_key = "toy"
    language = "en"

    def __init__(
        self, replies: list[Reply], budget: int = 1_000, params: dict[str, Any] | None = None
    ):
        self.params = params or {}
        self.llm = ScriptedLLM(replies)
        self.budget = TokenBudget(budget, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = HarnessSettings()
        self.events: list[dict[str, Any]] = []
        self.writes: dict[str, Any] = {}
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def llm_calls(self) -> int:
        return self.llm.calls

    def llm_tools(self, role: str) -> ScriptedLLM:
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None = None,
        *,
        check: bool = True,
    ) -> None:
        assert activity_type.startswith("toy.")
        self.events.append({"type": activity_type, **payload})

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        action: str = "",
    ) -> Answer:
        return answered(self, option_id=recommended, label=recommended, text="", by="researcher")
