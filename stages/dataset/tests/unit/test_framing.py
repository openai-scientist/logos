"""The frame of a question: a topic label, 2 to 4 options with a description, the recommended
option first."""

from __future__ import annotations

from typing import Any

from logos_engine.context import Answer, AskOption
from logos_engine.harness import bound_workspace

from logos_dataset import framing
from logos_dataset.tools import dataset_tools
from logos_dataset.tools import population as ask_population
from tests.fixtures import pair
from tests.support import asks, call, meanings, prepared

OPTIONS = [
    AskOption(id="a", label="Developers", description="Only these rows."),
    AskOption(id="everyone", label="Everyone in the table", description="No limit."),
]


def framed() -> list[AskOption]:
    return framing.recommended_first(OPTIONS, "a")


def test_a_question_in_the_frame_has_no_problem():
    assert framing.frame_problems("Audience", "Who is it about?", framed()) == []


def test_the_recommended_option_goes_first_and_is_marked():
    options = framing.recommended_first(OPTIONS, "everyone")
    assert [o.id for o in options] == ["everyone", "a"]
    assert options[0].label == "Everyone in the table (recommended)"
    assert options[1].label == "Developers"


def test_each_break_of_the_frame_is_named():
    long_header = framing.frame_problems("A topic that is too long", "Q?", framed())
    assert any("topic label" in p for p in long_header)
    plain = framing.frame_problems("Audience", "Q?", OPTIONS)  # nothing marked recommended
    assert any("recommended" in p for p in plain)
    undescribed = [AskOption(id="a", label="A (recommended)"), OPTIONS[1]]
    assert any(
        "option a has no description" in p for p in framing.frame_problems("Hi", "Q?", undescribed)
    )
    assert any("ellipsis" in p for p in framing.frame_problems("Audience", "Q…", framed()))
    many = [
        *framed(),
        AskOption(id="b", label="B", description="d"),
        AskOption(id="c", label="C", description="d"),
    ]
    assert any("2 to 4" in p for p in framing.frame_problems("Audience", "Q?", many))


def test_the_audience_question_is_in_the_frame():
    options = [
        AskOption(id="c1", label="Developers", description=ask_population._ABOUT_THEM),
        AskOption(id="everyone", label="Everyone", description=ask_population._ABOUT_ALL),
    ]
    assert (
        framing.frame_problems(
            ask_population.HEADER, "Who?", framing.recommended_first(options, "c1")
        )
        == []
    )


EXPOSURE = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"}
OUTCOME = {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
QUESTION = "How does the work setting relate to job satisfaction among employed people?"


async def test_the_question_the_stage_puts_about_the_audience_follows_the_frame(tmp_path):
    ctx, ws = prepared(
        tmp_path, validation=False, primary=pair.primary_frame().to_csv(index=False).encode()
    )
    meanings(ws)
    asks(ws, QUESTION)
    call(ctx, ws, "map_question", question=QUESTION, requirements=[EXPOSURE, OUTCOME])
    seen: dict[str, Any] = {}

    async def ask_async(question, options, recommended, why, **more) -> Answer:
        seen.update(question=question, options=options, header=more.get("header", ""))
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")

    ctx.ask_async = ask_async
    held = next(t for t in dataset_tools() if t.tool.name == "ask_population")
    with bound_workspace(ws):
        await held.tool.run(ctx, held.tool.args())
    assert seen, "the audience question was not put"
    assert framing.frame_problems(seen["header"], seen["question"], seen["options"]) == []


def test_every_checkpoint_has_a_topic_label_within_the_limit():
    from logos_dataset.checkpoints import CHECKPOINTS, HEADERS

    assert set(HEADERS) == set(CHECKPOINTS)
    assert all(0 < len(c.header) <= framing.HEADER_MAX for c in CHECKPOINTS.values())


async def test_every_question_about_an_action_follows_the_frame(tmp_path):
    from logos_contract.actions import ActionGroup, ActionType, Level, PermissionPolicy, Presence
    from logos_engine.harness import ActionPipeline, Actor

    from logos_dataset.checkpoints import CHECKPOINTS

    ctx, ws = prepared(tmp_path)
    asked: list[tuple[str, str, list[AskOption]]] = []

    async def ask_async(question, options, recommended, why, **more) -> Answer:
        asked.append((more.get("header", ""), question, options))
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")

    async def run():
        return None

    ctx.ask_async = ask_async
    policy = PermissionPolicy(presets={"dataset": "co_work"}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "dataset", [], lambda: None, checkpoints=CHECKPOINTS)
    for name in CHECKPOINTS:
        action = ActionType(name=name, group=ActionGroup.content_judgment, floor=Level.must_ask)
        await pipeline.submit(action, {"object_ref": "x"}, Actor.agent, run)
    assert len(asked) == len(CHECKPOINTS)
    for header, question, options in asked:
        assert framing.frame_problems(header, question, options) == [], header


def test_the_question_at_the_end_of_the_stage_follows_the_frame():
    from logos_engine.harness.stage_review import _options

    from logos_dataset.checkpoints import STAGE_REVIEW_HEADER

    for last in (False, True):
        problems = framing.frame_problems(
            STAGE_REVIEW_HEADER, "Accept the stage?", _options(last, True)
        )
        assert problems == []
