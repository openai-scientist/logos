from types import SimpleNamespace

import pytest

from logos_data.record import MemoryRecord
from logos_data.statements import AFTER_OUTCOME, BEFORE_OUTCOME, Statement, standing
from logos_question import handoff as handoff_api
from logos_question import phases
from logos_question.handoff import REQUEST_BACK, HandoffRefused, handoff, schema_errors
from logos_question.objects import (
    Chain,
    Critique,
    DataHandoffRef,
    Decision,
    Handed,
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
    ready = {c["name"]: c["holds"] for level in document["readiness"]["levels"]
             for c in level["conditions"]}  # fmt: skip
    assert ready["testable"] is True
    # that no reviewer read it stops nothing: it is a limit of what is handed
    assert document["ready_for_design"] is False
    assert not any("review" in r for r in document["not_ready"])
    assert "No independent reviewer read the question." in document["limitations"]
    # a hypothesis is handed as a proposal, with what it rests on and what is not known
    first = document["hypotheses"][0]
    assert first["status"] == "proposed, not tested"
    assert first["support"] == [{"id": "sourcecard-1", "from": "literature", "role": "mechanism",
                                 "title": "Work and grades", "quote": "Work hours"}]  # fmt: skip
    assert first["uncertainty"] == []  # stated before looking, no direction claimed


def test_a_part_of_the_question_no_hypothesis_covers_is_said_and_stops_nothing():
    """The run of 30/12 on students: three habits chosen, one handed on, and nobody was told."""
    record = MemoryRecord()
    asked = {"x": ["study_hours", "group_study", "job"], "y": ["grade"]}
    main = record.append(_question("Which habits go with the grade?", "associate", main=True,
                                   chosen_by="person:lan", targets=asked))  # fmt: skip
    _theory_citation(record)
    held = {"x": ["group_study"], "y": ["grade"], "covariates": ["study_hours", "job"]}
    record.append(
        _hypothesis(main, "Group study goes with a higher grade.").model_copy(
            update={"columns": held}
        )
    )
    said = "the question also asks about job, study_hours, and no hypothesis says"
    assert [x for x in handoff(record, data_version="dv-1")["limitations"] if said in x]
    record.append(
        _hypothesis(main, "Hours and a job go with it too.").model_copy(
            update={"id": "hypothesis-2", "columns": {**asked, "x": ["study_hours", "job"]}}
        )
    )
    assert not any("also asks about" in x
                   for x in handoff(record, data_version="dv-1")["limitations"])  # fmt: skip


def test_a_handoff_no_longer_stands_once_what_it_handed_changed():
    record = MemoryRecord()
    main = record.append(_question("Does work lower the GPA?", main=True, chosen_by="person:dat"))
    record.append(_hypothesis(main, "More hours, lower GPA."))
    made = record.append(Handed(
        question=main.id, document_sha256="a" * 64, by="person:dat",
        basis_sha256=phases.publication_basis(record),
    ))  # fmt: skip
    assert phases.handed_of(record).id == made.id
    record.append(_hypothesis(main, "More hours, lower GPA in the first year."))
    assert phases.handed_of(record) is None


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
    assert not any(x in u for x in ("followup", "leak", "finding-")
                   for u in standing["uncertainty"])  # fmt: skip
    # what else the handoff relates to the same outcome is named, to be weighed against it
    assert any(u.startswith("the data handoff also relates spend, y") for u in
               standing["uncertainty"])  # fmt: skip
    assert standing["support"][0]["statistics"]["p_value"] == 2e-16
    # a result it was stated after is what it grew from, never handed as a test of it
    assert standing["support"][0]["role"] == "suggested_it"
    unknown = " | ".join(standing["uncertainty"])
    assert "visits, y: p 2e-16 on 490 rows of the exploration part" in unknown
    assert "confirmed only on unseen rows" in unknown and "only its sign" in unknown
    bare = SimpleNamespace(grounds=[], chain=None, look="before", looked=[], prediction=None,
                           test=None, sesoi=None, columns={})  # fmt: skip
    assert _standing(record, bare, "the same rows")["uncertainty"] == [
        "it rests on no data item and no kept study yet"
    ]


def test_published_handoff_keeps_the_verified_document():
    record = MemoryRecord()
    question = record.append(_question("What can the data answer?", "effect", main=True,
                                       chosen_by="person:dat"))  # fmt: skip
    _theory_citation(record)
    record.append(
        _hypothesis(question, "Work lowers GPA.").model_copy(update={"prediction": "< 0"})
    )
    record.append(_hypothesis(question, "Weak students work more.", rival=True))
    _ready(record)
    snapshot = handoff_api.publish(record, by="person:dat")
    original = snapshot.document
    assert original == handoff(record)
    assert len(original["hypotheses"]) == 2
    assert handoff_api.read_snapshot(snapshot) == original
    altered = {**original, "limitations": ["changed after publishing"]}
    with pytest.raises(HandoffRefused, match="hash"):
        handoff_api.read_snapshot(snapshot.model_copy(update={"document": altered}))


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

    def when(moment):
        return {
            "followup_score": Statement("followup_score", "timing", moment, "said", "", "", "p")
        }

    data = DataView(version="v1", columns=frozenset({"followup_score", "y"}), roles={},
                    confirmed={}, domain=None, certainty=None, domain_by_person=False,
                    timing=when(AFTER_OUTCOME))  # fmt: skip
    assert any("followup_score" in line for line in handoff(record, data=data)["limitations"])
    known = handoff(record, data=replace(data, timing=when(BEFORE_OUTCOME)))
    assert not any("followup_score" in line for line in known["limitations"])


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


def test_the_size_handed_on_is_the_last_one_the_researcher_gave_for_its_outcome():
    record, said = MemoryRecord(), []

    def handed(value, metric="USD", outcome="price"):
        given = Sesoi(value=value, metric=metric, source="They said it")
        size = handoff_api._size(record, SimpleNamespace(sesoi=given), {"outcome": [outcome]})
        return size["value"], size["metric"], size.get("given_by")

    def told(status, amount=250.0):
        said.append(Statement("price", "size_that_matters", {"amount": amount, "unit": "USD"},
                              status, "what filming costs", "", status))  # fmt: skip
        record.known = standing(said)

    told("assumed")
    assert handed(5) == (5, "USD", None)
    told("said")
    assert handed(5) == handed(3, "GPA points") == (250, "USD", "researcher")
    assert handed(5, outcome="wait") == (5, "USD", None)
    told("said", 300.0)  # the last answer is the one that counts
    told("assumed", 1.0)
    assert handed(250) == (300, "USD", "researcher")


def test_a_size_told_after_the_hypothesis_counts_and_a_moment_told_is_a_change_of_the_work():
    record = MemoryRecord()
    targets = {"outcome": ["gpa"], "exposure": ["hours"]}
    main = record.append(_question("Does work lower the GPA?", targets=targets))
    claim = _hypothesis(main, "More hours, lower GPA.")
    record.append(claim.model_copy(update={"prediction": "< 0"}))

    def sizeless():
        row = phases._hypothesis_row(record, None, [], [main], True)
        return row.criteria["magnitude"].evidence.get("hypotheses")

    assert sizeless()
    before = phases.review_basis(record)
    amount = {"amount": 0.2, "unit": "GPA points"}
    made = Statement("gpa", "size_that_matters", amount, "said", "", "r1", "user:d", "s1")
    record.known = standing([made])
    assert not sizeless()
    sized = phases.review_basis(record)
    when = Statement("hours", "timing", "before_groups", "said", "", "r2", "user:d", "s2")
    record.known = standing([made, when])
    assert len({before, sized, phases.review_basis(record)}) == 3
