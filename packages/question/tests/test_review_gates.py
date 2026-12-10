"""A review is a person's answer about the current version, not an old stop marker."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import decisions, framing, outputs, phases
from logos_question.handoff import HandoffRefused, handoff
from logos_question.objects import CausalSketch, Decision, Edge, Question, Stopped


def _question(record, text="A", family="describe", **fields):
    return record.append(Question(
        text=text, source="researcher", kind=family, family=family,
        ceiling="describe" if family == "describe" else "explore",
        proposed_by="person", **fields,
    ))


def _review(record, stop, question, choice, response="answer", known=True):
    return decisions.record_decision(
        record, stop=stop, subject=question.id, choice=choice, response=response,
        known=known, by="person", **phases.review_bindings(record, stop, question.id),
    )


def test_purpose_fit_is_explicit_current_and_latest_negative_answer_closes_it():
    record = MemoryRecord()
    a = _question(record, main=True, chosen_by="person")
    framing.write_purpose(record, use="Allocate care", by="person")
    assert not phases.purpose_fit(record)
    with pytest.raises(ValueError, match="current main"):
        phases.review_bindings(record, phases.PURPOSE_FIT, "old-question")
    _review(record, phases.PURPOSE_FIT, a, "aligned")
    assert phases.purpose_fit(record)
    _review(record, phases.PURPOSE_FIT, a, "not_aligned")
    assert not phases.purpose_fit(record)
    _review(record, phases.PURPOSE_FIT, a, "aligned", response="delegate", known=False)
    assert not phases.purpose_fit(record)
    _review(record, phases.PURPOSE_FIT, a, "aligned")
    framing.write_purpose(record, use="Allocate a different service", by="person")
    assert not phases.purpose_fit(record)
    _review(record, phases.PURPOSE_FIT, a, "aligned")
    b = _question(record, text="B", main=True, chosen_by="person", based_on=[a.id])
    assert not phases.purpose_fit(record)
    assert phases.review_approved(record, phases.PURPOSE_FIT, b.id) is False


def test_threat_review_requires_current_question_and_current_dag():
    record = MemoryRecord()
    q = _question(record, family="effect", threats=["selection"], main=True,
                  chosen_by="person")  # fmt: skip
    with pytest.raises(ValueError, match="causal graph"):
        phases.review_bindings(record, phases.RIVALS, q.id)
    record.append(CausalSketch(question=q.id, edges=[Edge(cause="x", effect="y")], by="agent:q"))
    _review(record, phases.RIVALS, q, "approve")
    assert phases.review_approved(record, phases.RIVALS, q.id)
    record.append(CausalSketch(question=q.id, edges=[Edge(cause="z", effect="y")], by="agent:q"))
    assert not phases.review_approved(record, phases.RIVALS, q.id)
    _review(record, phases.RIVALS, q, "approve")
    newer = record.append(q.model_copy(update={
        "id": "new-threat-version", "version": 2,
        "based_on": [q.id], "threats": ["measurement"],
    }))
    assert not phases.review_approved(record, phases.RIVALS, newer.id)
    with pytest.raises(ValueError, match="current threats"):
        phases.review_bindings(record, phases.RIVALS, q.id)


def test_rejection_reasons_follow_active_selection_without_inventing_legacy_reasons():
    record = MemoryRecord()
    a = _question(record, "A", main=True, chosen_by="person")
    b = _question(record, "B")
    record.append(Decision(stop="choose", subject=a.id, choice="main", by="person",
                           own_reason="A serves the goal", rejection_reasons={b.id: "B is broad"}))
    shown = {q["text"]: q for q in outputs.output(record, None, "question")["questions"]}
    assert shown["A"]["selection_reason"] == "A serves the goal"
    assert shown["B"]["rejection_reason"] == "B is broad"
    a2 = record.append(a.model_copy(update={"id": "a-unselected", "main": False,
                                    "chosen_by": None, "based_on": [a.id]}))
    b2 = record.append(b.model_copy(update={"id": "b-selected", "main": True,
                                    "chosen_by": "person", "based_on": [b.id]}))
    record.append(Decision(stop="choose", subject=b2.id, choice="main", by="person",
                           rejection_reasons={a2.id: "A misses the population"}))
    shown = {q["text"]: q for q in outputs.output(record, None, "question")["questions"]}
    assert shown["A"]["rejection_reason"] == "A misses the population"
    assert shown["B"]["rejection_reason"] is None
    changed = record.append(a2.model_copy(update={"id": "a-new-meaning", "text": "A now asks C",
                                           "based_on": [a2.id]}))
    shown = {q["text"]: q for q in outputs.output(record, None, "question")["questions"]}
    assert shown[changed.text]["rejection_reason"] is None


def test_main_threatened_question_cannot_bypass_review_by_leaving_threats_empty():
    record = MemoryRecord()
    q = _question(record, family="associate", main=True, chosen_by="person")
    framing.write_purpose(record, use="Allocate care", by="person")
    _review(record, phases.PURPOSE_FIT, q, "aligned")
    with pytest.raises(HandoffRefused, match="threats"):
        handoff(record)
    stopped = MemoryRecord()
    stopped.append(Stopped(why="No credible data", by="person"))
    assert handoff(stopped)["outcome"] == "stopped"
    record.append(Stopped(why="No credible data", by="person"))
    # A chosen main takes precedence over a prior stop; the user must revise it or unselect it.
    with pytest.raises(HandoffRefused, match="threats"):
        handoff(record)


def test_purpose_fit_shows_as_unmet_when_no_purpose_was_written():
    """Handoff refuses without a purpose fit, so progress never hides that exit."""
    record = MemoryRecord()
    a = _question(record, main=True, chosen_by="person")
    row = next(p for p in phases.progress(record, None) if p["key"] == "handoff")
    assert {e["key"]: e["met"] for e in row["exit"]}["purpose_fit"] is False
    with pytest.raises(HandoffRefused, match="purpose"):
        handoff(record)
    assert a.id
