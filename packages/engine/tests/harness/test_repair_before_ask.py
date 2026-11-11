"""A confirmed blocking finding goes back to the agent once per version, before the researcher is
asked, while a review round is left; the refusal is not the researcher's."""

import asyncio
from dataclasses import replace

from logos_contract.base import Severity

from logos_engine.harness import (
    Actor,
    HarnessFinding,
    HarnessTool,
    Reviewer,
    no_fix,
    to_engine_spec,
)
from logos_engine.harness.actions import NOT_APPROVED
from logos_engine.harness.review import return_blocking, review_before, reviewed_record
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff

from .toy_engine import (
    FINISH,
    SELECT_SET,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    ScriptedLLM,
    _verify,
    published,
    select_set_tool,
    tool_reply,
)

SCENARIO = "a reader sees no sign the greeting was chosen"
SELECT = ("select_set", {"ids": ["a"]})


class Shared(ScriptedLLM):
    def __call__(self, role, config, usage, settings=None):
        return self


def _spec(log: list[str]):
    wording = TOY_WITH_REVIEW.reviewers[0]

    async def review(ctx, obj):
        log.append(obj["text"])
        return await wording.review(ctx, obj)

    return replace(
        TOY_WITH_PINNED,
        tools=[
            *TOY_WITH_PINNED.tools[:-1],
            HarnessTool(replace(select_set_tool, mutates=True), SELECT_SET.name),
        ],
        reviewers=[replace(wording, review=review)],
        review_object="greeting",
        fix=no_fix,
        reviewed_actions={SELECT_SET.name: "greeting"},
        repair_before_ask=True,
    )


async def _gate(h, run_id):
    pause = Backoff()
    async with asyncio.timeout(5):
        while not (gate := (await h.state(run_id))["open_gate"]):
            await pause()
    return gate


async def _approve_and_publish(h, run_id, gate):
    await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


async def test_a_blocking_finding_is_repaired_and_reviewed_before_the_researcher_is_asked(tmp_path):
    log: list[str] = []
    llm = Shared(
        [
            tool_reply(("set_greeting", {"text": "Hello world"}), SELECT),
            tool_reply(("set_greeting", {"text": "Hello there"}), SELECT),
            tool_reply(FINISH),
        ]
    )
    async with EngineHarness(to_engine_spec(_spec(log)), tmp_path, client_factory=llm) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert log == ["Hello world", "Hello there"]
        assert "did not refuse" in str(llm.sent[1][0]) and "say hello again" in str(llm.sent[1][0])
        assert SCENARIO not in gate["prompt"]
        await _approve_and_publish(h, run_id, gate)
        gaps, body = published(h)
    assert body == {"greeting": "Hello there"} and gaps == []


async def test_a_version_that_did_not_change_is_not_sent_back_a_second_time(tmp_path):
    log: list[str] = []
    llm = Shared(
        [
            tool_reply(("set_greeting", {"text": "Hello world"}), SELECT),
            tool_reply(SELECT),
            tool_reply(FINISH),
        ]
    )
    async with EngineHarness(to_engine_spec(_spec(log)), tmp_path, client_factory=llm) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert log == ["Hello world"] and SCENARIO in gate["prompt"]
        await _approve_and_publish(h, run_id, gate)
        gaps, _ = published(h)
    assert gaps == [f"known risk at greeting.text: {SCENARIO}"]


async def test_a_stage_without_the_field_puts_the_finding_in_the_question(tmp_path):
    log: list[str] = []
    spec = replace(_spec(log), repair_before_ask=False)
    llm = Shared(
        [tool_reply(("set_greeting", {"text": "Hello world"}), SELECT), tool_reply(FINISH)]
    )
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=llm) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert SCENARIO in gate["prompt"]
        await _approve_and_publish(h, run_id, gate)


def _blocking() -> HarnessFinding:
    return HarnessFinding(
        category="logic",
        severity=Severity.blocking,
        anchor="plan.steps",
        evidence="quote of plan.steps",
        failure_scenario="plan.steps is wrong",
        fix="repair plan.steps",
    )


def _reviewer(*findings: HarnessFinding) -> Reviewer:
    async def review(ctx, obj):
        return list(findings)

    return Reviewer("r", frozenset({"logic"}), review, _verify)


async def test_the_refusal_names_the_finding_and_is_not_counted_as_the_researchers(ctx, ws):
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, [_reviewer(_blocking())], 2)
    words = return_blocking(ws, "plan", 2)
    assert "repair plan.steps" in words and not words.startswith(NOT_APPROVED)
    assert reviewed_record(ws, "plan")["returned"] is True
    assert return_blocking(ws, "plan", 2) == ""


async def test_with_no_round_left_the_finding_stays_a_known_risk_and_is_not_sent_back(ctx, ws):
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, [_reviewer(_blocking())], 1)
    assert return_blocking(ws, "plan", 1) == ""
    assert reviewed_record(ws, "plan")["known_risks"]


async def test_a_new_version_can_be_sent_back_again_while_a_round_is_left(ctx, ws):
    reviewers = [_reviewer(_blocking())]
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, reviewers, 3)
    assert return_blocking(ws, "plan", 3)
    ws.put("plan", {"steps": [1, 2]}, Actor.agent)
    await review_before(ctx, "plan", ws, reviewers, 3)
    assert return_blocking(ws, "plan", 3)


async def test_a_version_with_no_blocking_finding_is_not_sent_back(ctx, ws):
    ws.put("plan", {"steps": [1]}, Actor.agent)
    await review_before(ctx, "plan", ws, [_reviewer()], 2)
    assert return_blocking(ws, "plan", 2) == ""
    assert return_blocking(ws, "unreviewed", 2) == ""
