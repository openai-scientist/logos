"""The timing question and the researcher's earlier answers on the same file. Earlier answers that
reply to this run's question whole are used as the researcher's, named in the lock question, and
can be asked again; anything less is asked, with the earlier word shown beside it, and settles
nothing by itself."""

import pytest
from logos_contract.artifacts import PROJECT_VIEWS, EarlierAnswer, ProjectViews
from logos_engine.harness import Actor, bound_workspace

import logos_experiment_design.tools.timing as timing_tool
from logos_experiment_design.earlier import carried_lines, carried_of
from logos_experiment_design.timing import ranked_columns, settled
from logos_experiment_design.tools.timing import ANSWER, DECLINE, UNKNOWN, carry_timing
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call, input_file

THREE = ["Country", "WorkExp", "Age"]
EARLIER_RUN = "aaaabbbb-0000-0000-0000-000000000000"
QUESTION = "Could RemoteWork have changed each of these columns?"
#: A question about another exposure: an answer to it says nothing about RemoteWork.
OTHER = "Could AISelect have changed each of these columns?"


def earlier(
    column: str, word: str, before: list[str] | None = None, question: str = OTHER
) -> EarlierAnswer:
    return EarlierAnswer(
        topic="timing",
        column=column,
        word=word,
        run_id=EARLIER_RUN,
        record_id=f"rec-{column}",
        question=question,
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
    assert "You answered before" in lines["Country"]
    assert "asked about other exposures, so answer again" in lines["Country"]
    assert "in an earlier run on this same file (run aaaabbbb)" in lines["Country"]
    assert "You answered changed" in lines["WorkExp"]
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
def test_an_earlier_answer_about_another_exposure_settles_nothing(at_timing, reply):
    ctx, ws = at_timing(earlier("Country", "before"), earlier("WorkExp", "before"))
    ctx.reply = reply
    assert call(ctx, ws, "confirm_timing")["ok"]
    assert _settled_by_memory(ws, {"Country": "before", "WorkExp": "before"}) == []


def test_positive_control_the_check_catches_an_answer_reused_from_memory(at_timing, monkeypatch):
    """A faulty hook that answers with the earlier words is caught by the same check."""
    ctx, ws = at_timing(earlier("Country", "before"), earlier("WorkExp", "before"))
    real = timing_tool._ask

    def reusing(ctx, ws, listed, carried=None):
        by, words, text, refusal = real(ctx, ws, listed, carried)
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


def whole(question: str = QUESTION, run_id: str = EARLIER_RUN) -> list[EarlierAnswer]:
    words = {"Country": "before", "WorkExp": "before", "Age": "changed"}
    return [
        EarlierAnswer(
            topic="timing",
            column=c,
            word=w,
            run_id=run_id,
            record_id=f"rec-{c}",
            question=question,
        )
        for c, w in words.items()
    ]


def test_earlier_answers_to_the_same_whole_question_are_used_and_named_not_asked(at_timing):
    ctx, ws = at_timing(*whole())
    result = call(ctx, ws, "confirm_timing")
    assert result["ok"] and result["carried"] == sorted(THREE), result
    assert not [q for q in ctx.asked if "Expert view:" in q], "nothing is asked again"
    held = ws.get("timing")
    assert {c: held["answers"][c]["choice"] for c in THREE} == {
        "Country": "agree",
        "WorkExp": "agree",
        "Age": "alternative",
    }
    assert {held["answers"][c]["by"] for c in THREE} == {"researcher"}
    assert held["carried"] == sorted(THREE) and held["status"] == "researcher"
    assert {"Country", "WorkExp"} <= set(settled(ws, "H1"))
    lines = carried_lines(ws)
    assert lines[0].startswith("Your earlier answers this plan uses")
    assert any("timing of Age: changed" in line and "run aaaabbbb" in line for line in lines)
    assert "answer no and say which" in lines[-1]


def test_an_answer_given_earlier_in_this_run_says_so(at_timing):
    ctx, ws = at_timing(*whole(run_id="this-run"))
    assert call(ctx, ws, "confirm_timing")["carried"] == sorted(THREE)
    assert carried_of(ws, "timing")["Country"]["where"] == "earlier in this run"


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param(whole(OTHER), id="another exposure"),
        pytest.param(whole("Could RemoteWork or AISelect have changed each..."), id="a cut"),
    ],
)
def test_positive_control_an_answer_about_other_exposures_is_asked(at_timing, answers):
    ctx, ws = at_timing(*answers)
    ctx.reply = ("researcher", DECLINE, "")
    result = call(ctx, ws, "confirm_timing")
    assert result["ok"] and "carried" not in result
    assert timing_question(ctx), "the question is put to the researcher"
    assert "You answered before" in timing_question(ctx)
    assert carried_lines(ws) == [] and "carried" not in ws.get("timing")


def test_a_used_answer_is_asked_again_when_the_agent_calls_and_the_new_answer_wins(at_timing):
    ctx, ws = at_timing(*whole())
    assert call(ctx, ws, "confirm_timing")["carried"]
    ctx.reply = ("researcher", DECLINE, "")
    result = call(ctx, ws, "confirm_timing")
    assert result["ok"] and "carried" not in result
    assert timing_question(ctx), "the researcher who wants to change it is asked"
    assert carried_of(ws, "timing") == {} and carried_lines(ws) == []
    assert "carried" not in ws.get("timing")
    # positive control: a timing answered in this run is not asked a third time
    asked = len(ctx.asked)
    assert call(ctx, ws, "confirm_timing") == {"error": "the timing is recorded already"}
    assert len(ctx.asked) == asked


def _rows(question: str) -> list[str]:
    """The columns the question asks, in its list before the earlier answers it uses."""
    body = question.split("Your earlier answers on this file")[0]
    return [line[2:].split()[0].rstrip(":") for line in body.splitlines() if line.startswith("- ")]


def test_only_the_column_never_answered_is_asked_and_the_others_are_named(at_timing):
    ctx, ws = at_timing(*whole()[:2])
    ctx.reply = ("researcher", DECLINE, "")
    result = call(ctx, ws, "confirm_timing")
    assert result["ok"] and result["carried"] == ["Country", "WorkExp"], result
    question = timing_question(ctx)
    assert _rows(question) == ["Age"], "only the column never answered is asked"
    assert "- Country: before, your answer in an earlier run on this same file (run aaaabbbb)" in (
        question
    )
    assert "send a column with a new word to change it" in question
    held = ws.get("timing")
    assert held["answers"]["Age"]["choice"] == "unknown"
    assert {held["answers"][c]["by"] for c in THREE} == {"researcher"}
    assert {"Country", "WorkExp"} <= set(settled(ws, "H1")) and "Age" not in settled(ws, "H1")
    lines = carried_lines(ws)
    assert any("timing of Country: before" in line for line in lines)
    assert not any("timing of Age" in line for line in lines), "Age was asked in this run"


def test_a_used_column_the_researcher_names_again_takes_the_new_word(at_timing):
    ctx, ws = at_timing(*whole()[:2])
    ctx.reply = ("researcher", ANSWER, "", {"Age": "before", "Country": "changed"})
    result = call(ctx, ws, "confirm_timing")
    assert result["carried"] == ["WorkExp"], result
    held = ws.get("timing")
    assert held["answers"]["Country"]["choice"] == "alternative"
    assert ["Country", "RemoteWork"] not in held["placed"]
    assert ["Age", "RemoteWork"] in held["placed"] and ["WorkExp", "RemoteWork"] in held["placed"]
    assert set(carried_of(ws, "timing")) == {"WorkExp"}


def test_with_no_researcher_present_only_their_earlier_answers_count(at_timing):
    ctx, ws = at_timing(*whole()[:2])
    ctx.reply = ("agent", ANSWER, "")
    assert call(ctx, ws, "confirm_timing")["carried"] == ["Country", "WorkExp"]
    answers = ws.get("timing")["answers"]
    assert answers["Age"]["choice"] == "no_researcher"
    assert answers["Country"]["by"] == "researcher"


def test_the_prelude_uses_nothing_until_every_listed_column_was_answered(at_timing):
    ctx, ws = at_timing(*whole()[:2])
    asked = len(ctx.asked)
    with bound_workspace(ws):
        assert carry_timing(ctx, ws) is False
    assert ws.get("timing") is None and len(ctx.asked) == asked
    # positive control: every listed column answered is used without a question
    ctx, ws = at_timing(*whole())
    asked = len(ctx.asked)
    with bound_workspace(ws):
        assert carry_timing(ctx, ws) is True
    assert ws.get("timing")["carried"] == sorted(THREE) and len(ctx.asked) == asked


def test_a_meaning_the_model_wrote_again_does_not_change_the_question(at_timing):
    """The meaning of a column is a model's reading of the dictionary and changes from run to
    run; the sentence an answer is matched on holds column names and code's words only."""
    ctx, ws = at_timing(*whole())
    rows = [
        {**row, "meaning": f"{row['column']} as another model read it"}
        for row in ws.get("variables")
    ]
    put(ws, "variables", rows, Actor.code)
    assert call(ctx, ws, "confirm_timing")["carried"] == sorted(THREE)
    # positive control: the meaning is in the question the researcher would read
    ctx, ws = at_timing(*whole(OTHER))
    put(ws, "variables", rows, Actor.code)
    ctx.reply = ("researcher", DECLINE, "")
    call(ctx, ws, "confirm_timing")
    assert "Country as another model read it" in timing_question(ctx)
