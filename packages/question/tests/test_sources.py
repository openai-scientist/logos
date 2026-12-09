"""Where a proposal comes from: an agent's question names its sources, each found on the record,
and every phase shows what it produced, with the phases built on a reworked one to read again."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import framing, outputs, phases, proposals, sources
from logos_question.objects import Gap, SourceCard

AGENT, PERSON = "agent:question", "person:dat"


def _fields(**extra):
    return {"text": "How many students work?", "source": "agent", "kind": "describe",
            "family": "describe", "proposed_by": AGENT, **extra}  # fmt: skip


def _card(record):
    return record.append(SourceCard(title="Work and grades", doi="10.1/x", quote="lower grades",
                                    quote_checked=True, included=True, reason="on topic",
                                    proposed_by=PERSON))  # fmt: skip


def test_an_agent_question_names_sources_that_are_on_the_record():
    record = MemoryRecord()
    with pytest.raises(ValueError, match="names the sources it comes from"):
        proposals.new_question(record, None, **_fields())
    with pytest.raises(ValueError, match="no such purpose"):
        proposals.new_question(record, None, **_fields(sources=["purpose"]))
    with pytest.raises(ValueError, match="no such card"):
        proposals.new_question(record, None, **_fields(sources=["card:sourcecard-made-up"]))
    with pytest.raises(ValueError, match="a source is one of"):
        proposals.new_question(record, None, **_fields(sources=["blog:somewhere"]))

    framing.write_purpose(record, use="Decide on a fund", if_a="open it", if_b="wait", by=PERSON)
    card = _card(record)
    made = proposals.new_question(record, None, **_fields(sources=["purpose", f"card:{card.id}"]))
    shown = sources.resolve(made.sources, record, None)
    assert [s["label"] for s in shown] == ["Decide on a fund", "Work and grades"]
    assert shown[1]["detail"]["quote"] == "lower grades"


def test_a_person_may_write_a_question_without_sources():
    record = MemoryRecord()
    made = proposals.new_question(record, None, **_fields(proposed_by=PERSON, source="researcher"))
    assert made.sources == []


def test_a_revision_checks_new_sources_and_keeps_the_old_ones_otherwise():
    record = MemoryRecord()
    framing.write_purpose(record, use="Decide", if_a="a", if_b="b", by=PERSON)
    asked = proposals.new_question(record, None, **_fields(sources=["purpose"]))
    with pytest.raises(ValueError, match="no such gap"):
        proposals.revise_question(record, None, asked.id, sources=["gap:none"])
    gap = record.append(Gap(kind="context", text="No study of Vietnam.", proposed_by=AGENT,
                            based_on=[_card(record).id]))  # fmt: skip
    moved = proposals.revise_question(
        record, None, asked.id, population="Vietnamese", sources=["purpose", f"gap:{gap.id}"]
    )
    assert moved.sources == ["purpose", f"gap:{gap.id}"]
    kept = proposals.revise_question(record, None, moved.id, unit="student")
    assert kept.sources == moved.sources


def test_each_phase_shows_its_output_and_keeps_it_when_left():
    record = MemoryRecord()
    framing.write_purpose(record, use="Decide", if_a="a", if_b="b", by=PERSON)
    proposals.new_question(record, None, **_fields(sources=["purpose"]))
    row = next(p for p in phases.progress(record, None) if p["key"] == "question")
    assert row["output"]["questions"][0]["sources"][0]["label"] == "Decide"

    phases.change_phase(record, None, "question", by=PERSON, summary="purpose set")
    done, _ = phases.change_phase(record, None, "literature", by=PERSON, summary="one question")
    assert done.output["questions"][0]["text"] == "How many students work?"


def test_going_back_marks_the_phases_built_on_the_old_result_to_read_again():
    record = MemoryRecord()
    for to in ("question", "literature", "gaps"):
        phases.change_phase(record, None, to, by=PERSON, summary="moved on")
    assert outputs.to_review(record) == []
    phases.change_phase(record, None, "question", by=PERSON, summary="redo",
                        reason="the question is too broad")  # fmt: skip
    assert outputs.to_review(record) == ["literature", "gaps"]
    phases.change_phase(record, None, "literature", by=PERSON, summary="narrower question")
    assert outputs.to_review(record) == ["literature", "gaps"]
    phases.change_phase(record, None, "gaps", by=PERSON, summary="studies read again")
    assert outputs.to_review(record) == ["gaps"]
    row = next(p for p in phases.progress(record, None) if p["key"] == "gaps")
    assert row["to_review"] is True


def test_a_question_to_the_researcher_at_a_choice_names_where_its_options_come_from():
    record = MemoryRecord()
    with pytest.raises(ValueError, match="at the gap stop names where"):
        sources.check_ask("gap", [], record, None)
    with pytest.raises(ValueError, match="no such gap"):
        sources.check_ask("gap", ["gap:made-up"], record, None)
    sources.check_ask("goal", [], record, None)  # the purpose is the researcher's own to say
    gap = record.append(Gap(kind="context", text="No study of Vietnam.", proposed_by=AGENT,
                            based_on=[_card(record).id]))  # fmt: skip
    sources.check_ask("gap", [f"gap:{gap.id}"], record, None)
