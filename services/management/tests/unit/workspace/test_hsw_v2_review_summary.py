from logos_data.objects import PhaseEntered
from logos_question import phases
from logos_question.objects import Critique, Handed, Objection, Question, Resolution

from management.workspace.question.store import QuestionRecord
from management.workspace.question.studio_review import review_summary


def test_empty_run_has_no_invented_review_or_publication():
    record = QuestionRecord([])
    before = list(record.lines)
    result = review_summary(record, None)
    assert result["critique"]["id"] is None
    assert result["workflow"]["current_phase"] is None
    assert result["handoff"] == {"current": False, "latest": None}
    assert result["readiness"]["level"] is None
    assert any(step["pending"] for step in result["exit_requirements"])
    assert record.lines == before


def test_review_answers_and_stale_legacy_handoff_are_traceable():
    record = QuestionRecord([])
    question = record.append(
        Question(
            text="What share?",
            source="researcher",
            kind="describe",
            family="describe",
            ceiling="explore",
            proposed_by="person",
            main=True,
            chosen_by="person",
        )
    )
    record.append(
        PhaseEntered(
            plan="question", phase="critique", from_phase="hypothesis", by="person", number=1
        )
    )
    critique = record.append(
        Critique(
            state="done",
            model="critic",
            on=[question.id],
            objections=[
                Objection(
                    subject=question.id,
                    text="Missing source",
                    evidence=["missing-1"],
                    harm="The share may be of other rows.",
                ),
                Objection(subject=question.id, text="Check scope"),
            ],
        )
    )
    answer = record.append(
        Resolution(
            critique=critique.id,
            objection=0,
            outcome="confirmed",
            why="Needs data",
            by="person",
            needs="New rows",
        )
    )
    old = record.append(
        Handed(question=question.id, document_sha256="0" * 64, by="person", basis_sha256="old")
    )
    record.append(
        Question(
            text="Another direction?",
            source="researcher",
            kind="describe",
            family="describe",
            ceiling="explore",
            proposed_by="person",
        )
    )
    before = list(record.lines)
    result = review_summary(record, None)
    assert result["critique"]["state"] == phases.critique_state(record) == "done"
    assert result["critique"]["id"] == critique.id
    assert result["critique"]["objections"][0]["evidence"] == ["missing-1"]
    assert result["critique"]["objections"][0]["resolution"]["id"] == answer.id
    assert result["critique"]["objections"][0]["harm"] == "The share may be of other rows."
    assert result["critique"]["objections"][1]["harm"] == ""
    assert result["critique"]["objections"][1]["resolution"] is None
    assert result["critique"]["blockers"] == phases.open_blockers(record)
    assert result["handoff"]["latest"]["id"] == old.id
    assert not result["handoff"]["latest"]["document_available"]
    assert not result["handoff"]["current"]
    assert result["workflow"]["current_phase"] == "critique"
    assert record.lines == before
