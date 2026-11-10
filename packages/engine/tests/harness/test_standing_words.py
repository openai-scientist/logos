"""What the researcher typed when they refused an action stands for the rest of the stage: every
later repair task shows it, a later question for the same action quotes it, and a resumed run
keeps it."""

from typing import Any

from logos_contract.actions import PermissionPolicy, Presence, Preset

from logos_engine.context import Answer, AskOption
from logos_engine.harness import ActionPipeline, Actor, Workspace, work
from logos_engine.harness.journal import HarnessState, Journal

from .test_attempt_notes import StoringCtx
from .toy_engine import GIVE_UP_REPLIES, GOOD_REPLIES, PINNED_REPLIES, SELECT_SET, TOY_WITH_PINNED

WORDS = "Select fewer hypotheses and say why the rest are left out."


class AskingCtx(StoringCtx):
    """A context whose researcher answers from a script of (option, typed words)."""

    def __init__(self, *args: Any, answers: list[tuple[str, str]], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.answers = list(answers)
        self.asked: list[str] = []

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
    ) -> Answer:
        self.asked.append(question)
        option, text = self.answers.pop(0) if self.answers else (recommended, "")
        return Answer(option_id=option, label=option, text=text, by="researcher")


def _pipeline(ctx: AskingCtx, ws: Workspace, journal: Journal) -> ActionPipeline:
    policy = PermissionPolicy(presets={"toy": Preset.co_work}, presence=Presence.present)
    return ActionPipeline(ctx, ws, policy, "toy", [], lambda: None, journal)


async def _noop() -> None:
    return None


def _task_texts(ctx: AskingCtx) -> str:
    return "\n".join(m["content"] for sent, _ in ctx.llm.sent for m in sent if m["role"] == "user")


async def test_a_typed_refusal_reaches_the_next_repair_task_and_the_next_question():
    ctx = AskingCtx(PINNED_REPLIES, answers=[("other", WORDS)])
    journal = Journal(ctx, HarnessState())
    ws = Workspace(ctx, journal)
    pipeline = _pipeline(ctx, ws, journal)
    assert await pipeline.submit(SELECT_SET, {"ids": ["a"]}, Actor.agent, _noop) is not None
    assert ws.researcher_words() == [WORDS]

    await work(ctx, TOY_WITH_PINNED, ws, pipeline, journal)

    tasks = _task_texts(ctx)
    assert "follow them" in tasks and f'- "{WORDS}"' in tasks and "cannot_repair" in tasks
    # the agent asked again through select_set: the question quotes the researcher
    assert f'You wrote earlier: "{WORDS}"' in ctx.asked[-1]


async def test_the_agents_latest_reason_joins_the_next_question():
    ctx = AskingCtx(GIVE_UP_REPLIES, answers=[])
    journal = Journal(ctx, HarnessState())
    ws = Workspace(ctx, journal)
    pipeline = _pipeline(ctx, ws, journal)
    await work(ctx, TOY_WITH_PINNED, ws, pipeline, journal)
    reason = "no tool can write a greeting in this language"
    assert journal.state.cannot_repair == reason

    await pipeline.submit(SELECT_SET, {"ids": ["a"]}, Actor.agent, _noop)
    assert f"The agent said it could not do this: {reason}" in ctx.asked[-1]
    assert "You wrote earlier" not in ctx.asked[-1]


async def test_a_task_that_does_not_give_up_clears_the_reason():
    ctx = AskingCtx([*GIVE_UP_REPLIES], answers=[])
    journal = Journal(ctx, HarnessState(), persist=False)
    journal.state.cannot_repair = "old reason"
    ws = Workspace(ctx, journal)
    ctx.llm = type(ctx.llm)(GOOD_REPLIES)
    await work(ctx, TOY_WITH_PINNED, ws, _pipeline(ctx, ws, journal), journal)
    assert journal.state.cannot_repair == ""


async def test_the_words_survive_a_resume():
    ctx = AskingCtx(PINNED_REPLIES, answers=[("other", WORDS)])
    journal = Journal(ctx, HarnessState())
    ws = Workspace(ctx, journal)
    await _pipeline(ctx, ws, journal).submit(SELECT_SET, {"ids": ["a"]}, Actor.agent, _noop)

    resumed = Journal.open(ctx)
    assert Workspace(ctx, resumed).researcher_words(SELECT_SET.name) == [WORDS]
    assert Workspace(ctx, resumed).researcher_words("toy.other") == []
