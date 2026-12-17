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
