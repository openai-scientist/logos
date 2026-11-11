"""A question a step puts through ``ctx.ask`` leaves one decision log line: what was asked, the
options shown, the choice and the typed words. A stored answer that a rerun replays leaves none."""

import asyncio
import json

from logos_contract import Phase
from logos_contract.actions import CATALOGUE

from logos_engine import AskOption, EngineSpec, Step, StepResult
from logos_engine.context import Answer
from logos_engine.harness import Actor
from logos_engine.harness.actions import answer_logger
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.permissions import policy_for
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff

OPTS = [AskOption(id="a", label="Zero"), AskOption(id="b", label="Missing")]


def _spec(run) -> EngineSpec:
    return EngineSpec(
        engine_key="ask",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, run)],
        primary_artifact="out.md",
        output_schemas={"out.md": "ask.out/v1"},
        activity_types=[
            "ask.assumption",
            "ask.ask_user",
            "ask.ask_user_answered",
            "ask.action",
        ],
    )


def _journaled(ctx) -> Journal:
    journal = Journal.open(ctx)
    ctx.bind_answer_log(answer_logger(ctx, journal, policy_for(ctx.request), ctx.step_key))
    return journal


def _lines(journal: Journal) -> str:
    return json.dumps([e.model_dump(mode="json") for e in journal.state.entries])


def _output(h) -> list[dict]:
    ((_, body),) = [(m, b) for m, b in h.platform.artifacts.values() if m.primary]
    return json.loads(body)


async def _finished(h, run_id) -> None:
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


async def test_a_researcher_answer_leaves_one_line_with_options_choice_and_words(tmp_path):
    async def run(ctx):
        journal = _journaled(ctx)
        await ctx.ask_async("Is a blank zero?", OPTS, "a", "the label is unclear")
        return StepResult(outputs={"out.md": _lines(journal)})

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        pause = Backoff()
        async with asyncio.timeout(5):
            while not (gate := (await h.state(run_id))["open_gate"]):
                await pause()
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="other", text="zero")
        await _finished(h, run_id)
        (line,) = _output(h)
    assert line["action"] == "s0.ask" and line["actor"] == "user" and line["level"] == "must_ask"
    assert line["options"] == ["Zero", "Missing", "None of these: type the answer"]
    assert line["chosen"] == "other" and line["typed"] == "zero"
    assert line["proposal"] == "Is a blank zero?\nRecommended: Zero"
    assert line["reason"] == "the label is unclear" and line["affected"] == []


async def test_an_auto_answer_leaves_one_line_by_the_agent(tmp_path):
    async def run(ctx):
        journal = _journaled(ctx)
        await ctx.ask_async("Is a blank zero?", OPTS, "a", "unsure")
        return StepResult(outputs={"out.md": _lines(journal)})

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await _finished(h, run_id)
        (line,) = _output(h)
    assert line["actor"] == "agent" and line["level"] == "auto" and line["chosen"] == "a"
    assert line["options"][:2] == ["Zero", "Missing"] and line["typed"] == ""


async def test_a_replayed_answer_leaves_no_new_line_but_a_fresh_question_does(tmp_path):
    async def run(ctx):
        journal = _journaled(ctx)
        await ctx.ask_async("First?", OPTS, "a", "w")
        ctx._asked = 0  # a rerun of the step meets the stored answer again
        await ctx.ask_async("First?", OPTS, "a", "w")
        replayed = len(journal.state.entries)
        await ctx.ask_async("Second?", OPTS, "a", "w")
        both = [e.proposal.split("\n")[0] for e in journal.state.entries]
        return StepResult(outputs={"out.md": json.dumps([{"replayed": replayed, "both": both}])})

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await _finished(h, run_id)
        (seen,) = _output(h)
    assert seen == {"replayed": 1, "both": ["First?", "Second?"]}


async def test_a_question_the_pipeline_puts_for_an_action_is_logged_once(pipeline, ctx):
    journal = Journal(ctx, HarnessState(), persist=False)
    log = answer_logger(ctx, journal, pipeline.policy, "s0")
    plain = ctx.ask_async

    async def ask_and_log(question, options, recommended, why, *, counted=True):
        answer = await plain(question, options, recommended, why, counted=counted)
        log(question, options, recommended, why, Answer.model_validate(answer.model_dump()))
        return answer

    ctx.ask_async = ask_and_log
    ctx.replies = ["approve"]

    async def run():
        return None

    await pipeline.submit(CATALOGUE["hypothesis.select_set"], {}, Actor.agent, run)
    assert len(pipeline.entries()) == 1 and journal.state.entries == []  # positive control below
    await ctx.ask_async("Plain question?", OPTS, "a", "w")
    assert [e.action for e in journal.state.entries] == ["s0.ask"]


async def test_a_sealed_ask_writes_its_recommendation_to_the_journal_after_the_answer(tmp_path):
    async def run(ctx):
        journal = _journaled(ctx)
        await ctx.ask_async("Is a blank zero?", OPTS, "a", "unclear", sealed=True)
        return StepResult(outputs={"out.md": _lines(journal)})

    async with EngineHarness(_spec(run), tmp_path / "runs") as h:
        run_id = await h.create("light")
        pause = Backoff()
        async with asyncio.timeout(5):
            while not (gate := (await h.state(run_id))["open_gate"]):
                await pause()
        assert "Recommended" not in gate["prompt"]
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="b")
        await _finished(h, run_id)
        (line,) = _output(h)
    assert line["proposal"] == "Is a blank zero?\nRecommended: Zero" and line["chosen"] == "b"
