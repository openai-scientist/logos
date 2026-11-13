"""A question a tool puts to the researcher goes through the harness: it has a topic label and
described options, it passes the frame of a question before the researcher sees it, and one that
breaks a rule is never asked."""

import pytest
from logos_engine.context import AskOption
from logos_engine.harness import Ask
from logos_engine.harness.questions import problems

from logos_experiment_design.tools import comparison
from tests.support import world
from tests.support.world import call

#: The first words of the questions the six tools ask, by tool.
TOOLS = {
    "ask_comparison": "Whom do you want to compare",
    "set_decision_rule": "worth acting on",
    "record_prior_knowledge": "already looked at this dataset",
    "record_premortem": "opposite of the prediction",
    "record_student_forecasts": "how likely is it that the data will support",
}


def as_asked(question: dict) -> Ask:
    return Ask(
        header=question["header"],
        text=question["text"],
        options=tuple(question["options"]),
        recommended=question["recommended"],
        why=question["why"],
        sealed=question["sealed"],
    )


def questions_about(ctx, words: str) -> list[Ask]:
    return [as_asked(q) for q in ctx.questions if words in q["text"]]


@pytest.fixture(scope="module")
def run_to_the_lock():
    """The stub that answered every question of a plan written up to the lock."""
    ctx, ws = world.filled("lock")
    # the stub plan places every column, so no timing question is asked; the student's own
    # forecast is not part of the plan up to the lock
    call(ctx, ws, "record_student_forecasts")
    return ctx


@pytest.mark.parametrize(("tool", "words"), list(TOOLS.items()))
def test_every_question_of_a_tool_passes_the_frame_of_a_question(run_to_the_lock, tool, words):
    found = questions_about(run_to_the_lock, words)
    assert found, f"{tool} asked nothing in the plan written up to the lock"
    for ask in found:
        assert problems(ask) == [], (tool, ask.header, problems(ask))
        assert ask.header and len(ask.header) <= 12


def test_the_questions_of_the_plan_have_a_topic_label_of_their_own(run_to_the_lock):
    labels = {q["header"] for q in run_to_the_lock.questions}
    assert {"Comparison", "Margin", "Pre-mortem", "Prior look", "Forecast"} <= labels
    assert "" not in labels


def test_a_sealed_question_stays_sealed_and_a_plain_one_keeps_its_suggestion_first(run_to_the_lock):
    by_words = {words: questions_about(run_to_the_lock, words) for words in TOOLS.values()}
    # the margin and the timing question hide the suggestion from the researcher
    assert all(a.sealed for a in by_words[TOOLS["set_decision_rule"]])
    for words in (
        TOOLS["ask_comparison"],
        TOOLS["record_premortem"],
        TOOLS["record_prior_knowledge"],
    ):
        assert all(not a.sealed and a.options[0].id == a.recommended for a in by_words[words])


def test_a_comparison_question_that_breaks_a_rule_is_never_asked(tmp_path, monkeypatch):
    ctx, ws = world.world(tmp_path)
    call(ctx, ws, "show_levels", **world.LEVELS)

    def broken(ws, hypothesis, variable):
        good = comparison_ask(ws, hypothesis, variable)
        return Ask(
            header="Which comparison do you want",  # longer than a topic label may be
            text=good.text,
            options=good.options,
            recommended=good.recommended,
            why=good.why,
        )

    comparison_ask = comparison._comparison_ask
    monkeypatch.setattr(comparison, "_comparison_ask", broken)
    ctx.asked.clear()
    result = call(ctx, ws, "ask_comparison")
    assert "was not asked" in result["error"] and "topic label" in result["error"]
    assert ctx.asked == [] and ws.get("comparison") is None


def test_with_the_checks_off_the_same_question_is_asked_without_the_frame(tmp_path, monkeypatch):
    ctx, ws = world.world(tmp_path, settings={"question_checks": False})
    call(ctx, ws, "show_levels", **world.LEVELS)
    comparison_ask = comparison._comparison_ask

    def broken(ws, hypothesis, variable):
        good = comparison_ask(ws, hypothesis, variable)
        return Ask(
            header="Which comparison do you want",
            text=good.text,
            options=good.options,
            recommended=good.recommended,
            why=good.why,
        )

    monkeypatch.setattr(comparison, "_comparison_ask", broken)
    ctx.asked.clear()
    assert call(ctx, ws, "ask_comparison")["ok"] is True
    assert len(ctx.asked) == 3  # a question of each hypothesis; the control of the test above


def test_an_option_that_says_nothing_is_a_problem_the_frame_names():
    bare = Ask(
        header="Forecast",
        text="How likely?",
        options=(
            AskOption(id="skip", label="Skip", description="Nothing is recorded."),
            AskOption(id="even", label="Even"),
        ),
        recommended="skip",
    )
    assert any("Even" in p for p in problems(bare))


def _as_before_the_frame(ctx, words: str) -> tuple[list[tuple[str, str]], str]:
    (question,) = [q for q in ctx.questions if words in q["text"]][:1]
    return [(o.label, o.description) for o in question["options"]], question["recommended"]


def test_with_the_checks_off_each_question_keeps_the_words_and_order_it_had_before_the_frame(
    tmp_path,
):
    ctx, ws = world.world(tmp_path, settings={"question_checks": False})
    world.fill(ctx, ws, until="lock")
    call(ctx, ws, "record_student_forecasts")
    expected = {
        TOOLS["record_prior_knowledge"]: (
            ["No, I have not looked at the data", "Skip: the plan will say this was not recorded"],
            "reject",
        ),
        TOOLS["record_premortem"]: (
            ["No reason comes to mind", "Skip: the plan will carry no reasons"],
            "reject",
        ),
        TOOLS["record_student_forecasts"]: (
            ["Skip: I give no forecast", "No lean either way (0.5)"],
            "skip",
        ),
        TOOLS["set_decision_rule"]: (
            [
                "I have no value in mind: use the one the agent proposes",
                "I have a value, but I cannot give it as one number",
            ],
            "reject",
        ),
    }
    for words, (labels, recommended) in expected.items():
        options, suggested = _as_before_the_frame(ctx, words)
        assert [label for label, _ in options] == labels, words
        assert all(not description for _, description in options), words
        assert suggested == recommended
    options, suggested = _as_before_the_frame(ctx, TOOLS["ask_comparison"])
    labels = [label for label, _ in options]
    assert labels[-1] == "I don't know: use the agent's proposal" and suggested == "unknown"
    assert all("compared with" in label for label in labels[:-1]) and len(labels) > 1
    assert all(not description for _, description in options)
