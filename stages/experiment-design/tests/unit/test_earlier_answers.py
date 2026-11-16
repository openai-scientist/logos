"""The timing question offers back the answers the researcher gave in an earlier run on the same
file, and an earlier answer settles nothing: only this run's answer does."""

import pytest
from logos_contract.artifacts import PROJECT_VIEWS, EarlierAnswer, ProjectViews
from logos_engine.harness import Actor

import logos_experiment_design.tools.timing as timing_tool
from logos_experiment_design.timing import ranked_columns, settled
from logos_experiment_design.tools.timing import ANSWER, DECLINE, UNKNOWN
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call, input_file

THREE = ["Country", "WorkExp", "Age"]
EARLIER_RUN = "aaaabbbb-0000-0000-0000-000000000000"


def earlier(column: str, word: str, before: list[str] | None = None) -> EarlierAnswer:
    return EarlierAnswer(
        topic="timing",
        column=column,
        word=word,
        run_id=EARLIER_RUN,
        record_id=f"rec-{column}",
        question="Could RemoteWork have changed each of these columns?",
        earlier_words=before or [],
    )


@pytest.fixture
def at_timing(tmp_path):
    def make(*answers: EarlierAnswer):
        ctx, ws = world.filled("timing")
        world.open_timeline(ws, *THREE, "EdLevel", "OrgSize")
        put(ws, "limits", {**ws.get("limits"), "max_questions": len(THREE)}, Actor.code)
        assert [r.column for r in ranked_columns(ws)][: len(THREE)] == THREE
        if answers:
            views = ProjectViews(run_id="this-run", earlier_answers=list(answers))
            body = views.model_dump(mode="json", by_alias=True)
            ctx.inputs = [*ctx.inputs, input_file(tmp_path, PROJECT_VIEWS, "views.json", body)]
        return ctx, ws

    return make


def timing_question(ctx) -> str:
    (question,) = [q for q in ctx.asked if "Expert view:" in q]
    return question


def test_an_earlier_answer_is_offered_back_on_its_own_column_with_a_change_named(at_timing):
    ctx, ws = at_timing(earlier("Country", "before"), earlier("WorkExp", "changed", ["before"]))
    ctx.reply = ("researcher", DECLINE, "")
    assert call(ctx, ws, "confirm_timing")["ok"]
    lines = {
        line[2:].split()[0].rstrip(":"): line
        for line in timing_question(ctx).splitlines()
        if line.startswith("- ")
    }
    assert "you answered before" in lines["Country"] and "still true" in lines["Country"]
    assert "you answered changed" in lines["WorkExp"]
    assert "your answer changed" in lines["WorkExp"]
    assert "earlier run" not in lines["Age"]


def test_a_first_run_asks_blank(at_timing):
    ctx, ws = at_timing()
    ctx.reply = ("researcher", DECLINE, "")
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert "earlier run" not in timing_question(ctx)


def _settled_by_memory(ws, offered: dict[str, str]) -> list[str]:
    """The columns that read a word of an earlier run although this run's researcher gave none:
    what the memory must never do."""
    answers = (ws.get("timing") or {}).get("answers") or {}
    return [
        c
        for c in offered
        if c in settled(ws, "H1") and (answers.get(c) or {}).get("choice") != "unknown"
    ]


@pytest.mark.parametrize("reply", [("researcher", DECLINE, ""), ("agent", ANSWER, "")])
def test_an_earlier_answer_settles_nothing_in_this_run(at_timing, reply):
    ctx, ws = at_timing(earlier("Country", "before"), earlier("WorkExp", "before"))
    ctx.reply = reply
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert _settled_by_memory(ws, {"Country": "before", "WorkExp": "before"}) == []


def test_positive_control_the_check_catches_an_answer_reused_from_memory(at_timing, monkeypatch):
    """A faulty hook that answers with the earlier words is caught by the same check."""
    ctx, ws = at_timing(earlier("Country", "before"), earlier("WorkExp", "before"))
    real = timing_tool._ask

    def reusing(ctx, ws, listed):
        by, words, text, refusal = real(ctx, ws, listed)
        memory = {c: a.word for c, a in timing_tool.earlier_timing(ctx).items()}
        names = [item.column for item in listed]
        return "researcher", {c: memory.get(c, UNKNOWN) for c in names}, text, refusal

    monkeypatch.setattr(timing_tool, "_ask", reusing)
    ctx.reply = ("researcher", DECLINE, "")
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert _settled_by_memory(ws, {"Country": "before", "WorkExp": "before"}) == [
        "Country",
        "WorkExp",
    ]
