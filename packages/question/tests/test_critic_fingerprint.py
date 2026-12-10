"""A critique certifies the exact evidence it read, not merely question IDs."""

from logos_data.record import MemoryRecord
from logos_question import framing, phases
from logos_question.objects import (
    Appraisal,
    CausalSketch,
    Critique,
    Edge,
    Gap,
    Question,
    SourceCard,
)


def _question(record):
    return record.append(Question(
        text="How many clients subscribe?", source="researcher", kind="describe",
        family="describe", ceiling="describe", proposed_by="person:one",
    ))


def _critique(record):
    return record.append(Critique(
        state="done", model="critic", on=phases.subjects(record),
        input_sha256=phases.critique_fingerprint(record),
    ))


def test_legacy_critique_loads_but_does_not_certify_handoff():
    record = MemoryRecord()
    _question(record)
    old = record.append(Critique(state="done", model="critic", on=phases.subjects(record)))
    assert old.input_sha256 is None
    assert phases.critique_state(record) == "done"
    assert not phases.critique_ready(record)


def test_purpose_change_stales_a_critique_without_changing_question_ids():
    record = MemoryRecord()
    _question(record)
    framing.write_purpose(record, use="Choose whom to call", by="person:one")
    _critique(record)
    assert phases.critique_ready(record)
    framing.write_purpose(record, use="Choose where to open a branch", by="person:one")
    assert phases.critique_state(record) == "stale"
    assert not phases.critique_ready(record)


def test_source_gap_and_appraisal_changes_stale_a_critique():
    record = MemoryRecord()
    _question(record)
    card = record.append(SourceCard(
        title="Campaign study", included=True, reason="on topic", proposed_by="agent:q",
    ))
    _critique(record)
    assert phases.critique_ready(record)
    record.append(Gap(kind="context", text="No local study", proposed_by="agent:q",
                      based_on=[card.id]))
    assert not phases.critique_ready(record)
    _critique(record)
    record.append(Appraisal(
        card=card.id, design="survey", risk_of_bias="unclear", applies="partly",
        why="another population", proposed_by="agent:q",
    ))
    assert phases.critique_state(record) == "stale"


def test_repeated_snapshot_has_one_fingerprint():
    record = MemoryRecord()
    _question(record)
    assert phases.critique_fingerprint(record) == phases.critique_fingerprint(record)


def test_current_dag_revision_stales_the_critique():
    record = MemoryRecord()
    question = _question(record)
    record.append(CausalSketch(
        question=question.id, edges=[Edge(cause="contact", effect="subscribe")], by="agent:q"
    ))
    _critique(record)
    assert phases.critique_ready(record)
    record.append(CausalSketch(
        question=question.id, edges=[Edge(cause="age", effect="subscribe")], by="agent:q"
    ))
    assert phases.critique_state(record) == "stale"
