from dataclasses import replace

import pytest

from logos_engine import SpecError
from logos_engine.harness import HarnessTool, to_engine_spec
from logos_engine.testing import EngineHarness, FakeLLMFactory

from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    STUBBORN_REPLIES,
    TOY,
    TOY_REVIEW_FIXED,
    TOY_REVIEW_LEFT_OPEN,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    published,
    set_greeting_tool,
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


async def test_the_review_step_repairs_a_blocking_finding(tmp_path):
    spec = to_engine_spec(TOY_WITH_REVIEW)
    async with EngineHarness(spec, tmp_path, client_factory=_factory(GOOD_REPLIES)) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        gaps, body = published(h)
        assert gaps == [] and body == {"greeting": "Hello again"}
        assert [e.payload["round"] for e in h.platform.of_type("toy.review")] == [1, 2]


@pytest.mark.parametrize(
    ("spec", "gaps"),
    [
        (TOY_REVIEW_FIXED, []),
        (
            TOY_REVIEW_LEFT_OPEN,
            [
                "review: open after review: greeting.text",
                "known risk at greeting.text: a reader sees no sign the greeting was chosen",
            ],
        ),
    ],
)
async def test_a_contract_item_judges_the_review_and_reviewers_read_the_workspace(
    tmp_path, spec, gaps
):
    async with EngineHarness(
        to_engine_spec(spec), tmp_path, client_factory=_factory(GOOD_REPLIES)
    ) as h:
        run = await h.create(mode="light")
        await h.wait_phase(run, "published")
        await h.wait_delivered(run)
        assert published(h)[0] == gaps


def test_the_adapter_declares_two_steps_and_the_harness_settings():
    spec = to_engine_spec(TOY)
    assert [(s.key, s.phase.value) for s in spec.steps] == [
        ("work", "drafting"),
        ("review", "reviewing"),
    ]
    assert spec.gates == () and spec.primary_artifact == "report.json"
    settings = spec.parse_settings({})
    assert (settings.item_budget_share, settings.review_max_rounds) == (0.2, 2)


def test_tool_with_undeclared_action_is_refused():
    with pytest.raises(SpecError):
        to_engine_spec(replace(TOY, tools=[HarnessTool(set_greeting_tool, "toy.unknown")]))


def test_engine_action_outside_the_engine_prefix_is_refused():
    action = TOY_WITH_PINNED.actions["toy.select_set"].model_copy(update={"name": "other.select"})
    with pytest.raises(SpecError):
        to_engine_spec(replace(TOY, actions={"other.select": action}))


def test_reviewers_without_a_fixer_are_refused():
    with pytest.raises(SpecError):
        to_engine_spec(replace(TOY_WITH_REVIEW, fix=None))


def test_two_contract_items_with_one_key_are_refused():
    with pytest.raises(SpecError, match="greeting"):
        to_engine_spec(replace(TOY, contract=[*TOY.contract, *TOY.contract]))
