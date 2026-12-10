"""Additive phase projections keep their established fields and source references."""

from logos_data.record import MemoryRecord
from logos_question import outputs, sources
from logos_question.objects import Decision, Gap, Hypothesis, Question, SourceCard


def _question(record: MemoryRecord, text: str) -> Question:
    return record.append(Question(
        text=text, source="researcher", kind="describe", family="describe",
        ceiling="describe", proposed_by="person", sources=["purpose"],
    ))


def test_decisions_and_gaps_keep_legacy_values_with_resolved_sources():
    record = MemoryRecord()
    old = record.append(Decision(stop="gap", subject="g", choice="keep", reason="legacy",
                                 sources=["card:gone"], by="person"))
    card = record.append(SourceCard(title="Study", quote="quoted", quote_checked=True,
                                    included=True, reason="fits", proposed_by="person"))
    gap = record.append(Gap(kind="context", text="Missing setting", proposed_by="agent:question",
                            based_on=[card.id, "gone"]))
    decision = outputs.output(record, None, "gaps")["decisions"][0]
    legacy_keys = ("stop", "subject", "choice", "known", "by", "sources")
    assert {key: decision[key] for key in legacy_keys} == {
        "stop": old.stop, "subject": old.subject, "choice": old.choice,
        "known": old.known, "by": old.by, "sources": old.sources,
    }
    assert decision["reason"] == "legacy" and decision["own_reason"] == ""
    assert decision["phase"] is None
    assert decision["sources_shown"] == sources.resolve(old.sources, record, None)
    shown = outputs.output(record, None, "gaps")["gaps"][0]
    assert {key: shown[key] for key in ("id", "kind", "text", "cards")} == {
        "id": gap.id, "kind": gap.kind, "text": gap.text, "cards": gap.based_on,
    }
    assert [ref.get("missing", False) for ref in shown["sources_shown"]] == [False, True]


def test_selection_reason_follows_the_active_question_lineage_only():
    record = MemoryRecord()
    a = _question(record, "A")
    b = _question(record, "B")
    a1 = record.append(a.model_copy(update={"id": "a-selected", "main": True,
                                     "chosen_by": "person", "based_on": [a.id]}))
    record.append(Decision(stop="choose", subject=a1.id, choice="main", reason="why A",
                           by="person", own_reason="why A", phase="question"))
    b1 = record.append(b.model_copy(update={"id": "b-selected", "main": True,
                                     "chosen_by": "person", "based_on": [b.id]}))
    record.append(a1.model_copy(update={"id": "a-unselected", "main": False,
                                 "chosen_by": None, "based_on": [a1.id]}))
    record.append(Decision(stop="choose", subject=b1.id, choice="main", reason="legacy B",
                           by="person", phase="question"))
    shown = {q["text"]: q for q in outputs.output(record, None, "question")["questions"]}
    assert shown["A"]["selection_reason"] is None
    assert shown["B"]["main"] is True
    assert shown["B"]["selection_reason"] is None
    b2 = record.append(b1.model_copy(update={"id": "b-revised", "based_on": [b1.id]}))
    shown = {q["id"]: q for q in outputs.output(record, None, "question")["questions"]}
    assert shown[b2.id]["chosen_by"] == "person"
    assert shown[b2.id]["selection_reason"] is None
    # A later explicit selection on A's own branch must supersede the earlier deselection.
    a2 = record.append(a1.model_copy(update={"id": "a-reselected", "based_on": ["a-unselected"]}))
    record.append(Decision(stop="choose", subject=a2.id, choice="main", by="person",
                           phase="question", own_reason="new reason"))
    assert outputs._selection_reason(record, a2) == "new reason"


def test_unrelated_choose_decisions_cannot_replace_a_selection_reason():
    record = MemoryRecord()
    question = _question(record, "A")
    selected = record.append(question.model_copy(update={
        "id": "chosen", "main": True, "chosen_by": "person", "based_on": [question.id],
    }))
    record.append(Decision(stop="choose", subject=selected.id, choice="main", by="person",
                           phase="question", own_reason="actual choice"))
    record.append(Decision(stop="choose", subject=selected.id, choice="other", by="person",
                           phase="question", own_reason="not a selection"))
    record.append(Decision(stop="choose", subject=selected.id, choice="main", by="another",
                           phase="question", own_reason="different actor"))
    assert outputs._selection_reason(record, selected) == "actual choice"


def test_hypothesis_reasoning_is_additive_and_ordered():
    record = MemoryRecord()
    question = _question(record, "A")
    record.append(Hypothesis(question=question.id, form="prediction", reasoning=["first", "then"],
                             statement="A increases B", refuted_if="No increase", look="before",
                             proposed_by="person"))
    shown = outputs.output(record, None, "hypotheses")["hypotheses"][0]
    assert shown["reasoning"] == ["first", "then"]
    assert shown["statement"] == "A increases B"


def test_retracted_card_keeps_missing_marker_without_changing_raw_gap_ids():
    record = MemoryRecord()
    card = record.append(SourceCard(title="Study", quote="quoted", quote_checked=True,
                                    included=True, reason="fits", proposed_by="person"))
    record.append(SourceCard(title="Study", quote="quoted", quote_checked=True,
                             included=False, reason="retracted", proposed_by="person",
                             based_on=[card.id]))
    record.append(Gap(kind="new", text="Still open", proposed_by="agent:question",
                      based_on=[card.id]))
    shown = outputs.output(record, None, "gaps")["gaps"][0]
    assert shown["cards"] == [card.id]
    assert shown["sources_shown"][0]["missing"] is True
