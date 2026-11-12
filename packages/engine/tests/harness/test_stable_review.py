"""Reviewers run at once, a ``stable`` reviewer judges its object while the repairs go on, its
findings stand for the version it judged, and a reviewer switched off does not run."""

import asyncio
from dataclasses import replace
from typing import Any

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine import Tool
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    CheckResult,
    ContractItem,
    HarnessTool,
    Reviewer,
    Workspace,
    current_workspace,
    review_loop,
    work,
)
from logos_engine.harness.review import STABLE_REVIEWS, stable_findings
from logos_engine.harness.spec import REVIEWERS_OFF, to_engine_spec
from logos_engine.testing import EngineHarness, tool_reply

from .conftest import FakeCtx
from .toy_engine import (
    FINISH,
    GOOD_REPLIES,
    SET_GREETING,
    TOY,
    TOY_WITH_REVIEW,
    GreetingArgs,
    ScriptedLLM,
    ToyCtx,
    _verify,
    published,
)


def _meeting(names: list[str]) -> list[Reviewer]:
    """Two reviewers that each wait until the other has started: run one after the other, the
    first waits for ever."""
    barrier = asyncio.Barrier(2)

    def reviewer(name: str) -> Reviewer:
        async def review(ctx: Any, obj: Any) -> list:
            names.append(name)
            await barrier.wait()
            return []

        return Reviewer(name, frozenset({"wording"}), review, _verify)

    return [reviewer("a"), reviewer("b")]


async def test_two_reviewers_run_at_once():
    ctx, started = FakeCtx(), []
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("greeting", {"text": "Hello"}, Actor.agent)

    async def no_fix(findings):
        return set()

    async with asyncio.timeout(2):
        outcome = await review_loop(ctx, "greeting", ws, _meeting(started), no_fix, together=True)
    assert sorted(started) == ["a", "b"] and outcome.findings == []
    with pytest.raises(TimeoutError):  # the control: one after the other never meet
        async with asyncio.timeout(0.3):
            await review_loop(ctx, "greeting", ws, _meeting([]), no_fix)


def _farewell(ctx: Any, args: GreetingArgs) -> dict[str, Any]:
    current_workspace().put("farewell", {"text": args.text}, Actor.agent)
    return {"ok": True}


FAREWELL = ContractItem(
    "farewell",
    "farewell",
    lambda ws: CheckResult(ws.get("farewell") is not None, "farewell is missing"),
)
TWO_ITEMS = replace(
    TOY_WITH_REVIEW,
    contract=[*TOY.contract, FAREWELL],
    tools=[
        *TOY.tools,
        HarnessTool(Tool("set_farewell", "Set it.", GreetingArgs, _farewell), SET_GREETING.name),
    ],
)
TWO_REPLIES = [
    tool_reply(("set_greeting", {"text": "Hello there"})),
    tool_reply(FINISH),
    tool_reply(("set_farewell", {"text": "Bye"})),
    tool_reply(FINISH),
]


async def test_a_stable_reviewer_judges_its_object_before_the_repairs_are_over():
    seen: list[Any] = []
    holder: list[Workspace] = []

    async def review(ctx: Any, obj: Any) -> list:
        seen.append((obj, holder[0].get("farewell")))
        return []

    stable = Reviewer("wording", frozenset({"wording"}), review, _verify, start="stable")
    ctx = ToyCtx(TWO_REPLIES, budget=100_000)
    ws = Workspace(ctx)
    holder.append(ws)
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    spec = replace(TWO_ITEMS, reviewers=[stable])
    await work(ctx, spec, ws, ActionPipeline(ctx, ws, policy, "toy", [], lambda: None))
    # it judged the greeting once its item was met, while the farewell was still to repair
    assert seen == [({"text": "Hello there"}, None)]
    assert [f.anchor for f in stable_findings(ws, "greeting")["wording"]] == []
    assert ws.get(STABLE_REVIEWS)["greeting"]["version"] == 1
    ws.put("greeting", {"text": "Hello again"}, Actor.agent)
    assert stable_findings(ws, "greeting") == {}  # a new version was not judged


async def test_a_reviewer_on_the_default_start_does_not_run_during_the_repairs():
    calls: list[Any] = []

    async def review(ctx: Any, obj: Any) -> list:
        calls.append(obj)
        return []

    ctx = ToyCtx(TWO_REPLIES, budget=100_000)
    ws = Workspace(ctx)
    policy = PermissionPolicy(presets={"toy": Preset.milestones}, presence=Presence.present)
    spec = replace(TWO_ITEMS, reviewers=[Reviewer("w", frozenset({"wording"}), review, _verify)])
    await work(ctx, spec, ws, ActionPipeline(ctx, ws, policy, "toy", [], lambda: None))
    assert calls == [] and ws.get(STABLE_REVIEWS) is None


class _Shared(ScriptedLLM):
    def __call__(self, role, config, usage, settings=None):
        return self


async def test_the_end_of_the_stage_takes_the_stable_review_of_the_same_version(tmp_path):
    steps: list[str] = []

    async def review(ctx: Any, obj: Any) -> list:
        steps.append(ctx.step_key)
        return []

    reviewer = Reviewer("wording", frozenset({"wording"}), review, _verify, start="stable")
    spec = replace(TOY_WITH_REVIEW, reviewers=[reviewer])
    model = _Shared(GOOD_REPLIES)
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=model) as h:
        run_id = await h.create(mode="auto")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, body = published(h)
        review = (h.manager.runs[run_id].store.step_dir("review") / "review.json").read_text()
    assert steps == ["work"]  # judged once, during the work; the end did not ask again
    assert gaps == [] and body == {"greeting": "Hello world"}
    assert '"rounds": 1' in review


async def test_a_stage_whose_reviewers_are_all_off_says_it_was_not_reviewed(tmp_path):
    reviewer = replace(TOY_WITH_REVIEW.reviewers[0], start="off")
    spec = replace(TOY_WITH_REVIEW, reviewers=[reviewer])
    model = _Shared(GOOD_REPLIES)
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=model) as h:
        run_id = await h.create(mode="auto")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, body = published(h)
    assert body == {"greeting": "Hello world"}  # the reviewer would have changed it
    assert any(REVIEWERS_OFF in gap for gap in gaps)


def test_a_reviewer_start_is_one_of_the_three():
    with pytest.raises(ValueError):
        Reviewer("w", frozenset(), lambda c, o: None, _verify, start="sometimes")  # type: ignore[arg-type]
