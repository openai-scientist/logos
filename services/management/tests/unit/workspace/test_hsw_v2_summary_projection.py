from logos_data.statements import Statement, standing
from logos_question.data_view import DataView
from logos_question.objects import Hypothesis, Intake, Question

from management.workspace.question import studio_summary
from management.workspace.question.store import QuestionRecord


def test_projection_preserves_originals_and_uncertainty():
    record = QuestionRecord([])
    text = "Long wording " * 30
    intake = Intake(problem=text, by="researcher")
    question = Question(
        text=text,
        source="researcher",
        kind="describe",
        family="describe",
        ceiling="describe",
        proposed_by="researcher",
    )
    hypothesis = Hypothesis(
        question=question.id,
        form="description",
        statement=text,
        refuted_if="A different result",
        look="after",
        looked=["look-1"],
        limits=["Exploratory"],
        proposed_by="researcher",
    )
    for item in (intake, question, hypothesis):
        record.append(item)
    data = DataView(
        version=None,
        columns=frozenset(),
        roles={},
        confirmed={},
        domain="I inferred it or am unsure",
        certainty="uncertain",
        domain_by_person=True,
        confirmation_rows=20,
        late_seal=None,
    )
    before = list(record.lines)
    context = studio_summary.context_summary(record, data)
    questions = studio_summary.questions_summary(record, data)
    hypotheses = studio_summary.hypotheses_summary(record, data)
    assert context["domain"] is None and context["domain_known"] is False
    assert context["objective"] == text and len(context["objective_display"]) <= 100
    assert context["data"]["holdout"]["late_seal"] is None
    assert questions[0]["question"] == text and len(questions[0]["title"]) <= 100
    assert questions[0]["hypothesis_ids"] == [hypothesis.id]
    assert hypotheses[0]["claim"] == text and hypotheses[0]["looked"] == ["look-1"]
    assert hypotheses[0]["sesoi"] is None and hypotheses[0]["test"] is None
    assert record.lines == before


def test_a_hypothesis_written_without_a_size_shows_the_one_the_researcher_gave():
    record = QuestionRecord([])
    question = Question(text="Do hours go with the score?", source="agent", kind="associate",
                        family="associate", ceiling="association", proposed_by="agent:assistant",
                        targets={"exposure": ["hours"], "outcome": ["score"]})  # fmt: skip
    hypothesis = Hypothesis(question=question.id, form="association", statement="More, higher",
                            refuted_if="No link", look="after", proposed_by="agent:assistant",
                            columns={"x": ["hours"], "y": ["score"]})  # fmt: skip
    for item in (question, hypothesis):
        record.append(item)
    assert studio_summary.hypotheses_summary(record, None)[0]["sesoi"] is None
    record.known = standing([Statement("score", "size_that_matters", {"amount": 1, "unit": "point"},
                                       "said", "1 point", "r1", "user:d")])  # fmt: skip
    shown = studio_summary.hypotheses_summary(record, None)[0]["sesoi"]
    assert (shown["value"], shown["metric"], shown["given_by"]) == (1, "point", "researcher")


def _data(domain):
    return DataView(
        version=None,
        columns=frozenset(),
        roles={},
        confirmed={},
        domain=domain,
        certainty="uncertain",
        domain_by_person=True,
    )


def test_a_yes_to_the_guessed_subject_keeps_the_subject():
    record = QuestionRecord([], facts={"context": {"domain": "Sleep and reaction time"}})
    assert studio_summary.shown_domain(record, _data("Yes")) == "Sleep and reaction time"
    assert studio_summary.shown_domain(record, _data("Driver safety")) == "Driver safety"
    context = studio_summary.context_summary(record, _data("Yes"))
    assert context["domain"] == "Sleep and reaction time" and context["domain_known"] is True


def test_a_yes_with_nothing_guessed_shows_no_subject():
    assert studio_summary.shown_domain(QuestionRecord([]), _data("Yes")) is None
