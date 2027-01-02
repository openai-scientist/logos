import json
from dataclasses import replace

import pytest
from logos_contract.actions import ActionGroup, ActionType

from logos_engine import BudgetExhausted, StageCapReached, Tool
from logos_engine.harness import (
    CheckResult,
    ContractItem,
    ContractOutcome,
    HarnessTool,
    Reviewer,
    no_fix,
    object_guard,
    to_engine_spec,
)
from logos_engine.testing import EngineHarness, FakeLLMFactory, tool_reply

from .toy_engine import (
    FINISH,
    GOOD_REPLIES,
    PINNED_REPLIES,
    SELECT_SET,
    STUBBORN_REPLIES,
    TOY,
    TOY_REVIEW_LEFT_OPEN,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    SelectArgs,
    _verify,
    published,
    review_complete,
)


def _factory(replies) -> FakeLLMFactory:
    return FakeLLMFactory(tool_replies={"stage": replies})


async def test_toy_engine_publishes_with_green_contract(tmp_path):
    spec = to_engine_spec(TOY)
    async with EngineHarness(spec, tmp_path, client_factory=_factory(GOOD_REPLIES)) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        gaps, body = published(h)
        assert gaps == [] and "toy.item" in h.platform.types()
        assert body == {"greeting": "Hello world"}


async def test_auto_mode_queues_pinned_and_ends_with_ready_gap(tmp_path):
    spec = to_engine_spec(TOY_WITH_PINNED)
    async with EngineHarness(spec, tmp_path, client_factory=_factory(PINNED_REPLIES)) as h:
        run = await h.create(mode="auto")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        assert "ready_to_select_set" in published(h)[0] and h.platform.of_type("toy.inbox_item")


async def test_an_item_that_never_greens_ends_as_a_gap(tmp_path):
    spec = to_engine_spec(TOY)
    async with EngineHarness(
        spec, tmp_path, client_factory=_factory(STUBBORN_REPLIES), token_cap=1000
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        assert published(h)[0] == ["greeting: greeting is missing"]
        assert [e.payload["kind"] for e in h.platform.of_type("toy.inbox_item")] == ["needs_you"]


def _guarded(render=lambda ws: ws.get("greeting")):
    guard = object_guard(
        "the Skeptic",
        {"wording"},
        "Look for a greeting that misleads.",
        render,
        object_name="greeting",
        max_chars=1_000,
    )
    return replace(TOY, reviewers=[guard], review_object="greeting", fix=no_fix)


async def test_a_reviewer_with_no_answer_is_a_gap_not_a_clean_review(tmp_path):
    factory = FakeLLMFactory(
        tool_replies={"stage": GOOD_REPLIES, "review": [tool_reply(content="not json")]}
    )
    async with EngineHarness(to_engine_spec(_guarded()), tmp_path, client_factory=factory) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        gaps, body = published(h)
        complete = review_complete(h)
        (review,) = h.platform.of_type("review.completed")
        assert review.payload["passed"] is False
        assert review.payload["error"]
    assert body == {"greeting": "Hello world"}
    [gap] = gaps
    assert gap.startswith("review by the Skeptic not done: ") and "scripted" not in gap
    assert complete is False


def _reviewer_raising(error: Exception) -> Reviewer:
    async def review(ctx, obj):
        raise error

    return Reviewer("wording", frozenset({"wording"}), review, _verify)


async def test_a_stage_cap_reached_in_the_review_keeps_the_handoff_and_records_a_gap(tmp_path):
    spec = replace(
        TOY_WITH_REVIEW, reviewers=[_reviewer_raising(StageCapReached("the stage token cap"))]
    )
    async with EngineHarness(
        to_engine_spec(spec), tmp_path, client_factory=_factory(GOOD_REPLIES)
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        gaps, body = published(h)
        complete = review_complete(h)
    assert body == {"greeting": "Hello world"}
    assert gaps == ["review not completed: the stage token cap"]
    assert complete is False


async def test_the_run_budget_reached_in_the_review_still_pauses_the_run(tmp_path):
    spec = replace(TOY_WITH_REVIEW, reviewers=[_reviewer_raising(BudgetExhausted("run budget"))])
    async with EngineHarness(
        to_engine_spec(spec), tmp_path, client_factory=_factory(GOOD_REPLIES)
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "paused")
        state = await h.state(run)
    assert state["pause_reason"] == "budget"


async def _fix_that_stops(ctx, ws, findings):
    raise StageCapReached("the stage token cap")


def _reserved_work():
    batch = ActionType(name="toy.review_batch", group=ActionGroup.read_compute)

    def review_batch(ctx, _args):
        ctx.llm().complete("screen a batch")
        return {"screened": 1}

    choice = replace(TOY.contract[0], reserve=lambda _ctx: (0, 2_000))
    return replace(
        TOY_WITH_PINNED,
        contract=[
            ContractItem("screen", "screen", lambda _ws: CheckResult(False), outcome="review"),
            ContractItem("map", "map", lambda _ws: CheckResult(False), outcome="review"),
            choice,
            ContractItem("claims", "selection", lambda ws: CheckResult(bool(ws.get("selection")))),
        ],
        tools=[
            *TOY_WITH_PINNED.tools,
            HarnessTool(
                Tool("review_batch", "Screen a batch.", SelectArgs, review_batch), batch.name
            ),
        ],
        actions={
            **TOY_WITH_PINNED.actions,
            batch.name: batch,
            SELECT_SET.name: SELECT_SET.model_copy(update={"group": ActionGroup.read_compute}),
        },
        outcomes=[
            ContractOutcome(
                "review",
                "screen the records",
                budget_share=0.8,
                reserve=lambda _ctx: (0, 5_000),
                withheld=("set_greeting", "select_set"),
            ),
        ],
        build_handoff=lambda ws: {
            "choice": ws.get("greeting"),
            "claims": ws.get("selection"),
        },
    )


@pytest.mark.parametrize("reserved", [False, True], ids=["stage-cap", "task-reserve"])
async def test_a_budget_limit_in_the_work_step_still_writes_the_handoff(tmp_path, reserved):
    if reserved:
        replies = [
            tool_reply(("review_batch", {})),
            tool_reply(("set_greeting", {"text": "Hello world"}), usage=(1200, 5)),
            tool_reply(FINISH),
            tool_reply(("select_set", {"ids": ["H1"]}), usage=(1200, 5)),
            tool_reply(FINISH),
        ]
        factory = FakeLLMFactory(tokens=(4980, 5), tool_replies={"stage": replies})
        async with EngineHarness(
            to_engine_spec(_reserved_work()),
            tmp_path,
            client_factory=factory,
            token_cap=10_000,
            settings={"item_budget_share": 0.4},
        ) as h:
            run = await h.create(mode="light")
            await h.wait_phase(run, "published")
            await h.wait_delivered(run)
            _, body = published(h)
        assert body == {"choice": {"text": "Hello world"}, "claims": {"ids": ["H1"]}}
        return

    replies = [
        tool_reply(("set_greeting", {"text": "Hi"})),
        tool_reply(("finish", {"note": "done"}), usage=(400, 50)),
    ]
    spec = replace(TOY_WITH_REVIEW, fix=_fix_that_stops)
    async with EngineHarness(
        to_engine_spec(spec), tmp_path, client_factory=_factory(replies), token_cap=450
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        gaps, body = published(h)
        complete = review_complete(h)
        reviews = h.platform.of_type("toy.review")
    assert body == {"greeting": "Hi"}
    assert complete is False
    assert gaps == [
        "greeting: greeting must start with Hello",
        "token cap 450 reached before step review",
    ]
    assert reviews == []  # no reviewer ran, and none could call the model


# -- the review reaches the Platform ----------------------------------------------------------


def _review_findings(h) -> list[dict]:
    """The `review.findings/v1` documents the Platform received, in upload order."""
    return [
        json.loads(content)
        for meta, content in h.platform.artifacts.values()
        if meta.schema_id == "review.findings/v1"
    ]


async def _published_review(tmp_path, spec) -> dict:
    async with EngineHarness(
        to_engine_spec(spec), tmp_path, client_factory=_factory(GOOD_REPLIES)
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        (report,) = _review_findings(h)
    return report


async def test_a_known_risk_is_published_as_one_open_blocking_finding(tmp_path):
    report = await _published_review(tmp_path, TOY_REVIEW_LEFT_OPEN)
    (finding,) = report["findings"]
    assert report["passed"] is False
    assert (finding["severity"], finding["open"], finding["author"]) == (
        "blocking",
        True,
        "reviewer",
    )
    assert finding["anchor"]["locator"] == "greeting.text"
    assert finding["kind"] == "fix"
    assert "a reader sees no sign the greeting was chosen" in finding["issue"]
    assert report["reviewed_artifact_id"]


@pytest.mark.parametrize("failed_writes", [0, 40], ids=["small", "large"])
async def test_a_task_runs_as_many_turns_as_its_work_needs_and_ends_when_the_agent_does(
    tmp_path, failed_writes
):
    # no turn cap and no share of the budget is set for a task: the large problem needs forty
    # turns more than the small one (more than any cap the stage used to carry), and both publish
    replies = [tool_reply(("set_greeting", {"text": f"try {n}"})) for n in range(failed_writes)]
    replies += [tool_reply(("set_greeting", {"text": "Hello world"})), tool_reply(FINISH)]
    factory = FakeLLMFactory(tokens=(100, 10), tool_replies={"stage": replies})
    async with EngineHarness(to_engine_spec(TOY), tmp_path, client_factory=factory) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        gaps, body = published(h)
        turns = [t for t in h.platform.types() if t.endswith("agent.turn")]
    assert gaps == [] and body == {"greeting": "Hello world"}
    assert len(turns) == failed_writes + 2
