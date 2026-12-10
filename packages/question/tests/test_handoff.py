import pytest

from logos_data.record import MemoryRecord
from logos_question.handoff import REQUEST_BACK, HandoffRefused, handoff, schema_errors
from logos_question.objects import Chain, Decision, Hypothesis, Question


def _align(record, question):
    from logos_question import framing, phases
    from logos_question.objects import CausalSketch, Edge

    framing.write_purpose(record, use="Choose the next study", by="person:dat")
    record.append(Decision(
        stop=phases.PURPOSE_FIT, subject=question.id, choice="aligned", by="person:dat",
        response="answer", reviewed_question=question.id,
        reviewed_purpose=framing.purpose(record).id,
    ))
    if question.family in phases.THREATENED:
        sketch = None
        if question.family == "effect":
            sketch = record.append(CausalSketch(
                question=question.id, edges=[Edge(cause="work", effect="GPA")], by="agent:q"
            ))
        record.append(Decision(
            stop=phases.RIVALS, subject=question.id, choice="approve", by="person:dat",
            response="answer", reviewed_question=question.id,
            reviewed_sketch=None if sketch is None else sketch.id,
        ))


def _question(text, family="effect", **extra):
    if family in ("compare", "associate", "predict", "effect"):
        extra.setdefault("threats", ["selection bias"])
    return Question(
        text=text,
        source="researcher",
        kind=family,
        family=family,
        ceiling="explore",
        proposed_by="agent:q",
        **extra,
    )


def _hypothesis(question, statement, rival=False):
    return Hypothesis(
        question=question.id,
        form="effect",
        statement=statement,
        refuted_if="Inside the SESOI.",
        chain=Chain(
            theory="Time allocation",
            theory_grounds=["sourcecard-1"],
            mechanism="Work hours displace study hours",
        ),
        rival_prediction="An inverted U" if rival else "",
        rival=rival,
        look="before",
        proposed_by="agent:q",
    )


def test_nothing_is_handed_before_a_person_chooses_the_main_question():
    record = MemoryRecord()
    record.append(_question("Does work lower the GPA?", main=True))
    with pytest.raises(HandoffRefused, match="chooses exactly one"):
        handoff(record)


def test_the_main_question_its_hypotheses_and_the_whole_denominator_are_handed():
    record = MemoryRecord()
    main = record.append(_question("Does work lower the GPA?", main=True, chosen_by="person:dat"))
    other = record.append(_question("Do weekend jobs differ?"))
    record.append(_hypothesis(main, "More hours, lower GPA."))
    record.append(_hypothesis(main, "Weak students work more.", rival=True))
    record.append(_hypothesis(other, "Weekend jobs hurt less."))
    record.append(
        Decision(stop=REQUEST_BACK, subject="data", choice="add year of study", by="person:dat")
    )
    _align(record, main)
    document = handoff(record, data_version="dv-1")
    assert schema_errors(document) == []
    assert document["question"]["id"] == main.id
    assert [h["rival"] for h in document["hypotheses"]] == [False, True]
    kept = {(c["kind"], c["kept"]) for c in document["considered"]}
    assert len(document["considered"]) == 5 and ("question", False) in kept
    # a stopped stage still shows the family of each question and the form of each hypothesis
    assert {c["family"] for c in document["considered"] if c["kind"] == "question"} == {"effect"}
    assert all(c["form"] for c in document["considered"] if c["kind"] == "hypothesis")
    assert document["requests_back"][0]["asked"] == "add year of study"


def test_a_describe_question_is_handed_with_no_hypothesis():
    record = MemoryRecord()
    main = record.append(
        _question("What share of students work?", "describe", main=True, chosen_by="person:dat")
    )
    _align(record, main)
    assert handoff(record)["hypotheses"] == []


def test_a_document_that_breaks_the_schema_is_named():
    assert schema_errors({"schema_version": "1.0.0"}) != []


@pytest.mark.parametrize(
    ("family", "targets"),
    [
        ("effect", {"exposure": ["work_hours"], "outcome": ["gpa"]}),
        ("compare", {"group": ["work_hours"], "measure": ["gpa"]}),
        ("predict", {"target": ["gpa"], "predictors": ["work_hours"]}),
    ],
)
def test_a_question_that_claims_something_is_not_handed_without_its_hypothesis(family, targets):
    from logos_question import data_view, proposals
    from tests.test_rules import _record

    record = _record()
    data = data_view.read(record)
    proposals.new_question(
        record, data, text="Do work hours matter for the GPA?", source="researcher", kind=family,
        family=family, targets=targets,
        proposed_by="person:dat", main=True, chosen_by="person:dat",
    )  # fmt: skip
    with pytest.raises(HandoffRefused, match="1 to 3 hypotheses"):
        handoff(record)


def test_a_stop_is_a_valid_result_handed_with_the_evidence_read():
    from logos_question.objects import Gap, SourceCard, Stopped
    from logos_question.phases import progress

    record = MemoryRecord()
    record.append(_question("Does work lower the GPA?"))
    card = record.append(
        SourceCard(title="Work and grades", quote="q", quote_checked=True, included=True,
                   reason="on topic", proposed_by="agent:q")
    )  # fmt: skip
    record.append(Gap(kind="context", text="No study here.", proposed_by="agent:q",
                      based_on=[card.id]))  # fmt: skip
    record.append(Stopped(why="no income column", needs=["family income"], by="person:dat"))
    document = handoff(record)
    assert document["outcome"] == "stopped" and document["question"] is None
    assert document["stopped"]["needs"] == ["family income"]
    assert document["evidence"]["gaps"][0]["cards"] == [card.id]
    assert schema_errors(document) == []
    exits = {e["key"]: e["met"] for e in progress(record, None)[-1]["exit"]}
    assert exits["chosen"] is True and exits["handed"] is False
    main = record.append(_question("How many work?", "describe", main=True, chosen_by="person:dat"))
    _align(record, main)
    assert handoff(record)["outcome"] == "handed"  # a choice replaces the stop
