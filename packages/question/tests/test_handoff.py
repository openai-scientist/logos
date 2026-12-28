from types import SimpleNamespace

import pytest

from logos_data.objects import Run
from logos_data.record import MemoryRecord
from logos_question import handoff as handoff_api
from logos_question import phases
from logos_question.handoff import REQUEST_BACK, HandoffRefused, handoff, schema_errors
from logos_question.objects import (
    Chain,
    Critique,
    DataHandoffRef,
    Decision,
    Hypothesis,
    Protocol,
    Question,
    Sesoi,
    SourceCard,
)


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


def _hypothesis(question, statement, rival=False, form="effect"):
    return Hypothesis(
        question=question.id,
        form=form,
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


def _theory_citation(record):
    return record.append(
        SourceCard(
            id="sourcecard-1",
            title="Work and grades",
            quote="Work hours",
            quote_checked=True,
            included=True,
            reason="Relevant cohort",
            proposed_by="agent:q",
        )
    )


def _ready(record):
    """What a study hands design only once it holds: the sensitive question answered and an
    independent review of what it hands."""
    record.append(Decision(stop="sensitive", subject="study", choice="no", by="person:dat"))
    record.data_handoff = DataHandoffRef(workspace_id="data-1", object_id="handoff-1", version=1)
    basis = phases.review_basis(record, include_stop=True)
    record.append(Critique(state="done", model="other", on=phases.subjects(record),
                           basis_sha256=basis))  # fmt: skip


def _described(record, question):
    """What a describe question holds: a main hypothesis of what the description will show and a
    rival with a different prediction, grounded on a kept card."""
    _theory_citation(record)
    return [
        record.append(_hypothesis(question, "Most students work.", form="structure")),
        record.append(_hypothesis(question, "Few students work.", rival=True, form="structure")),
    ]


def test_nothing_is_handed_before_a_person_chooses_the_main_question():
    record = MemoryRecord()
    record.append(_question("Does work lower the GPA?", main=True))
    with pytest.raises(HandoffRefused, match="chooses one main question"):
        handoff(record)


def test_the_main_question_its_hypotheses_and_the_whole_denominator_are_handed():
    record = MemoryRecord()
    main = record.append(_question("Does work lower the GPA?", main=True, chosen_by="person:dat"))
    other = record.append(_question("Do weekend jobs differ?"))
    _theory_citation(record)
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
    # with no review run, it is not ready for design, and says why
    assert document["ready_for_design"] is False
    assert any("did not read what is handed" in r for r in document["not_ready"])
    # a hypothesis is handed as a proposal, with what it rests on and what is not known
    first = document["hypotheses"][0]
    assert first["status"] == "proposed, not tested"
    assert first["support"] == [{"id": "sourcecard-1", "from": "literature", "role": "mechanism",
                                 "title": "Work and grades", "quote": "Work hours"}]  # fmt: skip
    assert first["uncertainty"] == []  # stated before looking, no direction claimed


def test_a_hypothesis_grown_after_a_look_is_handed_with_its_numbers_and_what_is_unknown():
    from types import SimpleNamespace

    from logos_question.handoff import _standing

    finding = {"id": "finding-v", "kind": "outcome_association", "columns": ["visits", "y"],
               "counts": {"n_rows": 490}, "part": "exploration", "reads_outcome": True,
               "statistics": {"p_value": 2e-16, "label": "hypothesis, not tested"}}  # fmt: skip
    spend = {**finding, "id": "finding-s", "columns": ["spend", "y"],
             "statistics": {"p_value": 1e-5}}  # fmt: skip
    later = {**spend, "id": "finding-l", "columns": ["followup", "y"]}
    barred = {**spend, "id": "finding-b", "columns": ["leak", "y"]}
    alone = {**spend, "id": "finding-y", "columns": ["y"]}
    record = MemoryRecord()
    record.facts = {"findings": [finding, spend, later, barred, alone]}
    h = SimpleNamespace(grounds=["finding-v"], chain=None, look="after", looked=["visits"],
                        prediction="< 0", sesoi=None, test=None,
                        columns={"x": ["visits"], "y": ["y"]})  # fmt: skip
    view = SimpleNamespace(
        roles={"y": "outcome"},
        known_before={"followup": False},
        constraints=({"kind": "forbidden_column", "columns": ["leak", "y"]},),
    )
    standing = _standing(record, h, "unseen rows", view)
    # a column known only after the outcome, one barred, or the outcome alone is no rival
    assert not any(u.startswith(("finding-l", "finding-b", "finding-y"))
                   for u in standing["uncertainty"])  # fmt: skip
    # what else the handoff relates to the same outcome is named, to be weighed against it
    assert any(u.startswith("finding-s: the data handoff also relates spend, y") for u in
               standing["uncertainty"])  # fmt: skip
    assert standing["support"][0]["statistics"]["p_value"] == 2e-16
    # a result it was stated after is what it grew from, never handed as a test of it
    assert standing["support"][0]["role"] == "suggested_it"
    unknown = " | ".join(standing["uncertainty"])
    assert "p 2e-16 on 490 rows of the exploration part" in unknown
    assert "confirmed only on unseen rows" in unknown and "only its sign" in unknown
    bare = SimpleNamespace(grounds=[], chain=None, look="before", looked=[], prediction=None,
                           test=None, sesoi=None, columns={})  # fmt: skip
    assert _standing(record, bare, "the same rows")["uncertainty"] == [
        "it rests on no data item and no kept study yet"
    ]


def test_a_describe_question_is_handed_with_its_main_hypothesis_and_a_rival():
    record = MemoryRecord()
    question = record.append(
        _question("What share of students work?", "describe", main=True, chosen_by="person:dat")
    )
    assert not any("needs a hypothesis" in line for line in handoff(record)["limitations"])
    held = _described(record, question)
    # what the study computed is handed with its numbers, not only its code
    run = record.append(Run(command="print(1)", image="i", sequence=0, output={"share": 0.4},
                            execution_status="succeeded", output_status="shown",
                            reads_outcome=True))  # fmt: skip
    assert handoff(record)["evidence"]["pilots"] == [
        {"id": run.id, "code": "print(1)", "output": {"share": 0.4}}
    ]
    review = Decision(stop="ethics_review", subject="all", choice="agreed", by="person:dat")
    record.append(review)
    assert handoff(record)["ethics"]["review"]["answer"] == "agreed"
    assert [h["id"] for h in handoff(record)["hypotheses"]] == [h.id for h in held]


def test_a_chosen_question_is_handed_with_hypotheses_design_can_test():
    record = MemoryRecord()
    question = record.append(
        _question("Does work lower the GPA?", main=True, chosen_by="person:dat")
    )
    assert any("needs a hypothesis" in line for line in handoff(record)["limitations"])

    _theory_citation(record)
    hypotheses = [
        record.append(_hypothesis(question, "More hours, lower GPA.")),
        record.append(_hypothesis(question, "Weak students work more.", rival=True)),
    ]
    document = handoff(record)
    assert [h["id"] for h in document["hypotheses"]] == [h.id for h in hypotheses]
    ready = {
        condition["name"]: condition["holds"]
        for level in document["readiness"]["levels"]
        for condition in level["conditions"]
    }
    assert ready["testable"] is True


def test_new_literature_moves_the_publication_and_only_a_changed_question_asks_for_a_new_review():
    record = MemoryRecord()
    question = record.append(_question("How many students work?", "describe", main=True,
                                      chosen_by="person:dat"))  # fmt: skip
    _described(record, question)
    _ready(record)
    snapshot = handoff_api.publish(record, by="person:dat")
    assert phases.handed_of(record) == snapshot
    record.append(Protocol(include=["student surveys"], exclude=["other populations"],
                           by="person:dat"))  # fmt: skip
    assert phases.critique_state(record) == "done"
    assert phases.handed_of(record) is None
    record.append(Question(
        **question.model_dump(exclude={"id", "version", "based_on", "text"}),
        version=2, based_on=[question.id], text="How many work at night?"))  # fmt: skip
    assert phases.critique_state(record) == "stale"


@pytest.mark.parametrize("family", ["describe", "effect"])
def test_published_handoff_keeps_the_verified_document(family):
    record = MemoryRecord()
    question = record.append(_question("What can the data answer?", family, main=True,
                                       chosen_by="person:dat"))  # fmt: skip
    if family == "effect":
        _theory_citation(record)
        record.append(
            _hypothesis(question, "Work lowers GPA.").model_copy(update={"prediction": "< 0"})
        )
        record.append(_hypothesis(question, "Weak students work more.", rival=True))
    else:
        _described(record, question)
    _ready(record)
    snapshot = handoff_api.publish(record, by="person:dat")
    original = snapshot.document
    assert original == handoff(record)
    assert len(original["hypotheses"]) == 2
    assert handoff_api.read_snapshot(snapshot) == original
    altered = {**original, "limitations": ["changed after publishing"]}
    with pytest.raises(HandoffRefused, match="hash"):
        handoff_api.read_snapshot(snapshot.model_copy(update={"document": altered}))


def test_a_document_that_breaks_the_schema_is_named():
    assert any("'question' is a required property" in e
               for e in schema_errors({"schema_version": "1.0.0"}))  # fmt: skip


@pytest.mark.parametrize(
    ("family", "targets"),
    [
        ("compare", {"group": ["work_hours"], "measure": ["gpa"]}),
        ("predict", {"target": ["gpa"], "predictors": ["work_hours"]}),
    ],
)
def test_a_question_handed_without_the_hypothesis_it_claims_says_so(family, targets):
    from logos_question import data_view, proposals
    from tests.test_rules import _record

    record = _record()
    data = data_view.read(record)
    proposals.new_question(
        record, data, text="Do work hours matter for the GPA?", source="researcher", kind=family,
        family=family, targets=targets,
        proposed_by="person:dat", main=True, chosen_by="person:dat",
    )  # fmt: skip
    assert any("needs a hypothesis" in line for line in handoff(record)["limitations"])


def test_a_stop_keeps_its_evidence_but_is_never_handed_to_design():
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
    last = next(phase for phase in progress(record, None) if phase["key"] == "critique")
    # one way on: a chosen question with hypotheses; a stop is not chosen and is not published
    assert {e["key"]: e["met"] for e in last["exit"]}["chosen"] is False
    with pytest.raises(HandoffRefused, match="no main question is chosen"):
        handoff_api.publish(record, by="person:dat")
    described = record.append(
        _question("How many work?", "describe", main=True, chosen_by="person:dat")
    )
    _described(record, described)
    assert handoff(record)["outcome"] == "handed"  # a choice replaces the stop


def _grounded_on(checked: bool):
    from logos_question.objects import SourceCard

    record = MemoryRecord()
    main = record.append(_question("Does work lower the GPA?", main=True, chosen_by="person:dat"))
    card = record.append(
        SourceCard(title="Work and grades", quote="q", quote_checked=checked, included=True,
                   reason="on topic", proposed_by="agent:q")
    )  # fmt: skip
    for h in (_hypothesis(main, "More hours, lower GPA."),
              _hypothesis(main, "Weak students work more.", rival=True)):  # fmt: skip
        chain = h.chain.model_copy(update={"theory_grounds": [card.id]})
        record.append(h.model_copy(update={"chain": chain}))
    return record, card


def test_whoever_decides_to_hand_on_a_claim_on_an_unfound_quote_is_never_handed():
    record, card = _grounded_on(checked=False)
    with pytest.raises(HandoffRefused, match=f"{card.id}: cited, but its quote was not found"):
        handoff(record)
    assert handoff(_grounded_on(checked=True)[0])["question"]


def test_a_hypothesis_cannot_hand_off_a_superseded_citation():
    record, original = _grounded_on(checked=True)
    record.append(
        SourceCard(
            title=original.title,
            quote="The corrected passage",
            quote_checked=True,
            included=True,
            reason="Rechecked after review",
            proposed_by="person:dat",
            based_on=[original.id],
        )
    )
    with pytest.raises(HandoffRefused, match="no longer eligible"):
        handoff(record)


def test_a_column_known_only_after_the_outcome_is_never_handed_as_its_cause():
    from dataclasses import replace

    from logos_question.data_view import DataView

    record = MemoryRecord()
    main = record.append(
        _question("Does follow-up raise renewal?", main=True, chosen_by="person:dat",
                  targets={"exposure": ["followup_score"], "outcome": ["y"]})
    )  # fmt: skip
    _theory_citation(record)
    record.append(_hypothesis(main, "More follow-up, more renewal."))
    record.append(_hypothesis(main, "Loyal customers get more follow-up.", rival=True))
    data = DataView(version="v1", columns=frozenset({"followup_score", "y"}), roles={},
                    confirmed={}, domain=None, certainty=None, domain_by_person=False,
                    known_before={"followup_score": False})  # fmt: skip
    assert any("followup_score" in line for line in handoff(record, data=data)["limitations"])
    known = handoff(record, data=replace(data, known_before={"followup_score": True}))
    assert not any("followup_score" in line for line in known["limitations"])
    # the person's word on it goes on to the design; the assistant's guess stays a limitation
    from logos_question.design_input import asked_of

    assert "known_after" not in asked_of(known, known["hypotheses"][0])
    document = handoff(record, data=data)
    assert asked_of(document, document["hypotheses"][0])["known_after"] == ["followup_score"]
    guessed = replace(data, timing_judged={"followup_score": "it reads like a later score"})
    document = handoff(record, data=guessed)
    assert "known_after" not in asked_of(document, document["hypotheses"][0])


def test_a_study_changed_after_its_review_is_handed_saying_so_unless_a_repair_was_checked():
    record = MemoryRecord()
    question = record.append(_question("How many students work?", "describe", main=True,
                                      chosen_by="person:dat"))  # fmt: skip
    _described(record, question)
    record.append(
        Critique(state="done", on=[question.id], basis_sha256=phases.review_basis(record))
    )
    record.append(Protocol(include=["student surveys"], by="person:dat"))
    unreviewed = "the study changed after the independent review"
    stale = handoff(record)
    assert stale["critique"]["state"] == "stale"
    assert any(unreviewed in line for line in stale["limitations"])
    # the platform passes a repair note only once a repair was rechecked against evidence
    repaired = handoff(record, repair_note="Added the protocol the reviewer asked for.")
    assert repaired["critique"]["state"] == "repaired"
    assert not any(unreviewed in line for line in repaired["limitations"])


def test_a_gap_that_does_not_stand_says_which_and_why():
    from logos_question.objects import Gap

    record, _card = _grounded_on(checked=True)
    gap = record.append(Gap(kind="context", text="No study of Vietnamese students",
                            proposed_by="agent:q", based_on=["sourcecard-gone"]))  # fmt: skip
    # a gap that does not stand goes to design as a limitation, saying which and why; it does
    # not keep design from taking the study over
    notes = handoff_api.readiness(record)["notes"]
    assert any(n.startswith(f"{gap.id}: ") for n in notes)


def test_a_study_from_literature_or_read_by_no_other_model_can_be_handed(monkeypatch):
    """Both were accepted at the start and could never be handed on."""
    record = MemoryRecord()
    monkeypatch.setattr(handoff_api, "critique_state", lambda _: "not_independent")

    def holds():
        (level,) = handoff_api.readiness(record)["levels"]
        return {c["name"]: c["holds"] for c in level["conditions"]}

    assert holds()["critique"] and not holds()["data"]
    record.question_intake = {"mode": "literature_only"}
    assert holds()["data"]


def _sized(size):
    return SimpleNamespace(sesoi=size, id="h", question="q", based_on=[])


def _said(answer, read=None, *, known=True, stop="sesoi"):
    size = None if read is None else Sesoi(value=read, metric="USD", source="They said it")
    return Decision(stop=stop, subject="q", choice=answer, known=known, by="p", size=size)


@pytest.mark.parametrize(("said", "size", "theirs"), [
    ([_said("250 dollars, what filming costs", 250)], 250, True),
    # what the words were read as is on the record: code reads no number in them again
    ([_said("Not 5, use 2", 2)], 5, False),
    ([_said("Not 5, use 2", 2)], 2, True),
    ([_said("half a point", 0.5)], 0.5, True),
    # recorded without its amount: who gave it is not recorded
    ([_said("250 USD")], 250, False),
    ([_said("I do not know", 250, known=False)], 250, False),
    ([_said("250", 250, stop="goal")], 250, False),
    # the last answer is the one that counts
    ([_said("5 USD", 5), _said("2 USD", 2)], 5, False),
    ([_said("5 USD", 5), _said("2 USD", 2)], 2, True),
])  # fmt: skip
def test_the_size_is_handed_on_as_the_researchers_only_when_their_answer_gives_it(
    said, size, theirs
):
    record = MemoryRecord()
    for decision in said:
        record.append(decision)
    given = Sesoi(value=size, metric="USD", source="They said it")
    handed = handoff_api._size(record, _sized(given))
    assert handed == given.model_dump() | ({"given_by": "researcher"} if theirs else {})


def test_an_amount_the_assistant_fills_in_or_takes_from_elsewhere_is_not_the_researchers():
    def given_by(*said, metric="USD"):
        record = MemoryRecord()
        for decision in said:
            record.append(decision)
        size = Sesoi(value=250, metric=metric, source="s")
        return handoff_api._size(record, _sized(size)).get("given_by")

    asked = _said("I don't know, you decide")
    read = _said("250 USD", 250).model_copy(update={"by": "agent:a", "based_on": [asked.id]})
    assert given_by(asked, read) is None
    assert given_by(_said("250 USD", 250), metric="percentage points") is None
    assert given_by(_said("250 USD", 250).model_copy(update={"subject": "q-other"})) is None
    assert given_by(_said("250 USD", 250)) == "researcher"
