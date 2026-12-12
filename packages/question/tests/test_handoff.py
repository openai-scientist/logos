import pytest

from logos_data.record import MemoryRecord
from logos_question import handoff as handoff_api
from logos_question import phases
from logos_question.handoff import REQUEST_BACK, HandoffRefused, handoff, schema_errors
from logos_question.objects import Chain, Critique, Decision, Hypothesis, Protocol, Question


def _question(text, family="effect", **extra):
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
    record.append(
        _question("What share of students work?", "describe", main=True, chosen_by="person:dat")
    )
    assert handoff(record)["hypotheses"] == []


def test_changing_the_literature_invalidates_review_and_publication_without_editing_the_question():
    record = MemoryRecord()
    question = record.append(_question("How many students work?", "describe", main=True,
                                      chosen_by="person:dat"))  # fmt: skip
    basis = phases.review_basis(record)
    record.append(Critique(state="done", on=[question.id], basis_sha256=basis))
    snapshot = handoff_api.publish(record, by="person:dat")
    assert phases.critique_state(record) == "done"
    assert phases.handed_of(record) == snapshot
    record.append(Protocol(include=["student surveys"], exclude=["other populations"],
                           by="person:dat"))  # fmt: skip
    assert phases.critique_state(record) == "stale"
    assert phases.handed_of(record) is None


@pytest.mark.parametrize("family", ["describe", "effect"])
def test_published_handoff_keeps_the_verified_document(family):
    record = MemoryRecord()
    question = record.append(_question("What can the data answer?", family, main=True,
                                       chosen_by="person:dat"))  # fmt: skip
    if family == "effect":
        record.append(_hypothesis(question, "Work lowers GPA."))
        record.append(_hypothesis(question, "Weak students work more.", rival=True))
    snapshot = handoff_api.publish(record, by="person:dat")
    original = snapshot.document
    assert original == handoff(record)
    assert len(original["hypotheses"]) == (2 if family == "effect" else 0)
    assert handoff_api.read_snapshot(snapshot) == original
    altered = {**original, "limitations": ["changed after publishing"]}
    with pytest.raises(HandoffRefused, match="hash"):
        handoff_api.read_snapshot(snapshot.model_copy(update={"document": altered}))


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
    last = progress(record, None)[-1]
    assert {e["key"]: e["met"] for e in last["exit"]}["chosen"] is True
    assert last["handed"] is False  # handing on is its own action
    record.append(_question("How many work?", "describe", main=True, chosen_by="person:dat"))
    assert handoff(record)["outcome"] == "handed"  # a choice replaces the stop
