from logos_data.objects import Pattern
from logos_data.record import MemoryRecord
from logos_question import data_view
from logos_question.objects import Decision


def _pattern(record: MemoryRecord, question: str) -> Pattern:
    return record.append(
        Pattern(
            description=question,
            run="run-1",
            columns=["hours", "gpa"],
            size=100,
            question=question,
            reads_outcome=True,
            after_outcome=False,
            runs=1,
            looks=1,
            proposed_by="agent:data",
        )
    )


def test_the_stage_starts_only_from_the_findings_a_handoff_carried_over():
    record = MemoryRecord()
    kept = _pattern(record, "Do students who work more have a lower GPA?")
    _pattern(record, "Do fourth-year students study less?")
    assert len(data_view.read(record).candidates) == 2  # nothing handed over: every finding

    record.append(Decision(stop=data_view.CARRY, subject=kept.id, choice="carried", by="u1"))
    assert [c.pattern for c in data_view.read(record).candidates] == [kept.id]
