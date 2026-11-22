"""The question at the end of a stage: only a present researcher accepts, a note alone does not
accept, the rounds are bounded and what is left over stays a gap."""

import asyncio
from dataclasses import replace

import pytest
from logos_contract.actions import ActionGroup, ActionType, Level, Presence

from logos_engine.harness import (
    Actor,
    Checkpoint,
    HarnessFinding,
    HarnessTool,
    to_engine_spec,
)
from logos_engine.harness.actions import DecisionEntry, Outcome
from logos_engine.harness.review import Revision
from logos_engine.harness.stage_review import SEND_BACK, pass_words
from logos_engine.testing import EngineHarness, FakeLLMFactory
from logos_engine.testing.backoff import Backoff

from .toy_engine import GOOD_REPLIES, TOY, TOY_WITH_REVIEW, published, set_greeting_tool

DRAFT = ActionType(name="toy.draft_greeting", group=ActionGroup.object_drafting)
WORDS = "Write the greeting of the report"
MILESTONES = {"presets": {"toy": "milestones"}, "presence": "present"}
NOTE = "Hello and welcome, friend"


def _seen_notes(log: list[str], changes: bool = True):
    async def fix(ctx, ws, findings: list[HarnessFinding]) -> Revision:
        log.extend(f.evidence for f in findings)
        if changes:
            ws.put("greeting", {"text": findings[0].evidence}, Actor.agent)
        return Revision(frozenset({"text"} if changes else ()))

    return fix


def _spec(
    log: list[str], *, changes: bool = True, drafting: bool = True, stage_review: bool = True
):
    """A toy whose greeting tool is a drafting action: at ``milestones`` it runs and becomes a
    review item. Its fix writes the researcher's note as the greeting."""
    tools = [HarnessTool(set_greeting_tool, DRAFT.name)] if drafting else TOY.tools
    return to_engine_spec(
        replace(
            TOY_WITH_REVIEW,
            tools=tools,
            actions={**TOY.actions, DRAFT.name: DRAFT},
            reviewers=[],
            stage_review=stage_review,
            review_object="greeting",
            fix=_seen_notes(log, changes),
            checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        )
    )


def _entry(action: str, outcome: Outcome, reason: str = "") -> DecisionEntry:
    return DecisionEntry(
        action=action,
        level=Level.auto,
        policy_version="v",
        actor=Actor.agent,
        presence=Presence.present,
        args_digest="d",
        outcome=outcome,
        reason=reason,
    )


def test_what_was_done_in_a_pass_is_built_from_done_and_refused_calls_only():
    checkpoints = {"toy.search": Checkpoint("Search the literature.", "w", "a", "r")}
    entries = [
        _entry("toy.search", Outcome.refused, "the protocol is locked"),
        _entry("toy.draft_greeting", Outcome.done),
        _entry("toy.draft_greeting", Outcome.queued),  # control: a queued call is not done
        _entry("toy.step.ask", Outcome.done),  # control: a question is not an action
    ]
    assert pass_words(entries, checkpoints).split("\n") == [
        "- draft greeting",
        "- refused: Search the literature [the protocol is locked]",
    ]


async def _next_gate(h, run_id, after: str | None = None):
    pause = Backoff()
    async with asyncio.timeout(5):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != after:
                return gate
            await pause()


async def _finish(h, run_id):
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


def _factory() -> FakeLLMFactory:
    return FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})


async def _run(tmp_path, spec, answers, policy=MILESTONES, settings=None):
    """Answer each question with the next of ``answers`` (option id, text); return the prompts, the
    gaps, the body and the run directory."""
    prompts: list[str] = []
    async with EngineHarness(spec, tmp_path, client_factory=_factory(), settings=settings) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        gate = None
        for option, text in answers:
            gate = await _next_gate(h, run_id, gate["gate_id"] if gate else None)
            prompts.append(gate["prompt"])
            reply = await h.answer(
                run_id, gate["gate_id"], action="answer", option_id=option, text=text
            )
            assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        gaps, body = published(h)
    return prompts, gaps, body


def _with_summary(tmp, summary=lambda ws: ["The code says fit."], accepted=None):
    spec = replace(
        TOY_WITH_REVIEW,
        tools=[HarnessTool(set_greeting_tool, DRAFT.name)],
        actions={**TOY.actions, DRAFT.name: DRAFT},
        reviewers=[],
        stage_review=True,
        review_object="greeting",
        fix=_seen_notes([]),
        checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        stage_review_summary=summary,
        on_stage_accepted=accepted,
    )
    return tmp, to_engine_spec(spec)


async def test_the_summary_of_the_stage_shows_in_the_question_and_only_a_researcher_accepts(
    tmp_path,
):
    accepted: list[str] = []

    def record(ws):
        accepted.append("yes")

    tmp, spec = _with_summary(tmp_path, accepted=record)
    [prompt], _, _ = await _run(tmp, spec, [("approve", None)])
    assert "The code says fit." in prompt and accepted == ["yes"]
    silent: list[str] = []
    tmp, spec = _with_summary(tmp_path / "away", accepted=lambda ws: silent.append("yes"))
    await _run(tmp, spec, [], policy={"presets": {"toy": "milestones"}, "presence": "away"})
    assert silent == []  # no researcher, nothing accepted


async def test_a_note_keeps_the_summary_unaccepted(tmp_path):
    accepted: list[str] = []
    tmp, spec = _with_summary(tmp_path, accepted=lambda ws: accepted.append("yes"))
    await _run(tmp, spec, [(SEND_BACK, NOTE), ("approve", None)])
    assert accepted == ["yes"]  # the last answer accepted; the note alone did not
    accepted.clear()
    tmp, spec = _with_summary(tmp_path / "two", accepted=lambda ws: accepted.append("yes"))
    await _run(tmp, spec, [(SEND_BACK, NOTE), (SEND_BACK, NOTE), (SEND_BACK, NOTE)])
    assert accepted == []


async def test_the_limit_leaves_the_note_as_a_gap_and_the_run_goes_on(tmp_path):
    seen: list[str] = []
    prompts, gaps, body = await _run(
        tmp_path,
        _spec(seen),
        [(SEND_BACK, "Hello first"), (SEND_BACK, "Hello second")],
        settings={"stage_review_max_rounds": 1},
    )
    assert seen == ["Hello first"] and body == {"greeting": "Hello first"}
    assert "A note you write now is kept as an open gap" in prompts[1]
    assert gaps == ["researcher's note not acted on, no revision is left: Hello second"]


async def test_a_note_that_changed_nothing_is_asked_again_and_the_researcher_decides(tmp_path):
    seen: list[str] = []
    prompts, gaps, _ = await _run(
        tmp_path, _spec(seen, changes=False), [(SEND_BACK, NOTE), ("approve", None)]
    )
    assert seen == [NOTE] and len(prompts) == 2 and gaps == []


@pytest.mark.parametrize(
    "policy",
    [
        {"presets": {"toy": "milestones"}, "presence": "away"},
        {"presets": {"toy": "autopilot"}, "presence": "present"},
    ],
)
async def test_no_question_when_away_or_at_autopilot_and_nothing_is_accepted(tmp_path, policy):
    async with EngineHarness(_spec([]), tmp_path, client_factory=_factory()) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        await _finish(h, run_id)
        assert h.platform.of_type("toy.ask_user") == []
    assert not list(tmp_path.rglob("stage_review.json"))
