"""confirm_timing puts one sealed question over every ranked column: the researcher sends one word
per column, a column left out reads unknown, "I don't know any of them" leaves every column
unconfirmed, and an answer code cannot read is refused once and then reads unknown."""

import pytest
from logos_engine.harness import Actor

from logos_experiment_design.plan import assemble
from logos_experiment_design.timing import (
    planned_set,
    ranked_columns,
    settled,
    timing_of,
    unsettled,
)
from logos_experiment_design.tools.timing import ANSWER, DECLINE
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call

#: The three ranked columns the question lists.
THREE = ["Country", "WorkExp", "Age"]


@pytest.fixture
def at_timing():
    ctx, ws = world.filled("timing")
    world.open_timeline(ws, *THREE, "EdLevel", "OrgSize")
    put(ws, "limits", {**ws.get("limits"), "max_questions": len(THREE)}, Actor.code)
    assert [r.column for r in ranked_columns(ws)][: len(THREE)] == THREE
    return ctx, ws


def replies(ctx, *answers):
    """The researcher answers the questions in order; the last answer serves any question after."""
    queue = list(answers)
    real = ctx.ask

    def ask(question, options, recommended, why, **kwargs):
        ctx.reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return real(question, options, recommended, why, **kwargs)

    ctx.ask = ask


def timing_questions(ctx):
    return [q for q in ctx.asked if "Expert view:" in q]


def forks(ws, hid):
    return {f["name"] for f in assemble(ws).robustness[hid]["forks"]}


def test_one_answer_per_column_follows_each_word_and_a_left_out_column_reads_unknown(at_timing):
    ctx, ws = at_timing
    a, b, c = THREE
    assert a in planned_set(ws, "H1") and b in planned_set(ws, "H1")
    replies(ctx, ("researcher", ANSWER, "", {a: "before", b: "changed"}))
    assert call(ctx, ws, "confirm_timing")["ok"]
    questions = timing_questions(ctx)
    assert len(questions) == 1 and questions[0] in ctx.sealed
    assert all(f"- {name}" in questions[0] for name in THREE)
    stored = ws.get("timing")
    assert stored["asked"] == THREE
    assert stored["answers"][a] == {"by": "researcher", "choice": "agree"}
    assert stored["answers"][b] == {"by": "researcher", "choice": "alternative"}
    assert stored["answers"][c]["choice"] == "unknown"
    for hid in ("H1", "H2"):
        assert a in settled(ws, hid) and b in settled(ws, hid)
        # b was in the planned set; the researcher said the exposure changed it
        assert b not in mapping(ws, "programs")[hid]["covariates"]
        assert stored["removed"][hid] == [b]
        # the columns ranked below the three are not listed and stay unconfirmed too
        assert unsettled(ws, hid)[0] == c
        assert a not in unsettled(ws, hid) and b not in unsettled(ws, hid)
        assert f"timing_{c}" in forks(ws, hid)
        assert f"timing_{a}" not in forks(ws, hid) and f"timing_{b}" not in forks(ws, hid)


def test_i_do_not_know_any_confirms_nothing_and_adds_a_fork_for_every_column(at_timing):
    ctx, ws = at_timing
    replies(ctx, ("researcher", DECLINE, ""))
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert len(timing_questions(ctx)) == 1
    for hid in ("H1", "H2"):
        assert settled(ws, hid) == set()
        assert timing_of(ws, hid) == (False, "not_confirmed")
        assert {f"timing_{c}" for c in THREE} <= forks(ws, hid)


def test_the_recommended_option_is_i_do_not_know_any_and_is_sealed(at_timing):
    ctx, ws = at_timing
    seen = []
    real = ctx.ask

    def ask(question, options, recommended, why, **kwargs):
        seen.append((recommended, kwargs, [o.id for o in options]))
        return real(question, options, recommended, why, **kwargs)

    ctx.ask = ask
    call(ctx, ws, "confirm_timing")
    # the header is the topic label the researcher sees over the question
    expected = {"counted": False, "sealed": True, "header": "Timing"}
    assert seen == [(DECLINE, expected, [ANSWER, DECLINE])]


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"Country": "maybe"}, "not one of before"),
        ({"NoSuchColumn": "before"}, "not a listed column"),
    ],
)
def test_an_answer_code_cannot_read_is_refused_once_then_reads_unknown(at_timing, params, reason):
    ctx, ws = at_timing
    replies(ctx, ("researcher", ANSWER, "", params))
    assert call(ctx, ws, "confirm_timing")["ok"]
    questions = timing_questions(ctx)
    assert len(questions) == 2  # asked, refused once, asked again; then it reads unknown
    assert "Your last answer was refused" not in questions[0]
    assert "Your last answer was refused" in questions[1] and reason in questions[1]
    stored = ws.get("timing")
    assert all(stored["answers"][c]["choice"] == "unknown" for c in THREE)
    for hid in ("H1", "H2"):
        assert settled(ws, hid) == set()
        assert {f"timing_{c}" for c in THREE} <= forks(ws, hid)


def test_a_refused_answer_corrected_on_the_second_ask_is_read(at_timing):
    ctx, ws = at_timing
    replies(
        ctx,
        ("researcher", ANSWER, "", {"Country": "maybe"}),
        ("researcher", ANSWER, "", {"Country": "before"}),
    )
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert len(timing_questions(ctx)) == 2
    assert ws.get("timing")["answers"]["Country"]["choice"] == "agree"
