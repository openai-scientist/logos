from logos_data.record import MemoryRecord
from logos_question import challenge, phases
from logos_question.handoff import handoff
from logos_question.objects import (
    Chain,
    Critique,
    Hypothesis,
    Objection,
    Question,
    SourceCard,
)


def _study(test=None, chosen=True):
    record = MemoryRecord()
    main = record.append(
        Question(
            text="Does work lower the GPA?",
            source="researcher",
            kind="effect",
            family="effect",
            ceiling="explore",
            proposed_by="agent:q",
            main=True,
            chosen_by="person:dat" if chosen else None,
        )
    )
    record.append(
        SourceCard(id="sourcecard-1", title="Work and grades", quote="Work hours",
                   quote_checked=True, included=True, reason="cohort", proposed_by="agent:q")
    )  # fmt: skip
    hypothesis, rival = (
        record.append(
            Hypothesis(
                question=main.id,
                form="effect",
                statement=statement,
                refuted_if="Inside the SESOI.",
                chain=Chain(theory="Time", theory_grounds=["sourcecard-1"],
                            mechanism="Displacement"),
                rival=is_rival,
                rival_prediction="Weaker students work more" if is_rival else "",
                look="before",
                proposed_by="agent:q",
                **({"test": test} if test else {}),
            )
        )  # fmt: skip
        for statement, is_rival in (("More hours, lower GPA.", False),
                                    ("Weak students work more.", True))
    )  # fmt: skip
    return record, main, hypothesis, rival


def _doubts(*points, **more):
    return Critique(state="done", objections=[
        Objection(subject=on, text=text, evidence=[on], blocking=False) for on, text in points
    ], **more)  # fmt: skip


def test_the_points_of_the_first_reading_keep_their_number_until_the_reviewer_closes_them():
    record, main, hypothesis, rival = _study()
    on = challenge.subjects(record)
    assert on == [main.id, hypothesis.id, rival.id]
    first = record.append(_doubts((hypothesis.id, "No rival."), (rival.id, "No grades."),
                                  early=True, on=on))  # fmt: skip
    assert phases.critique_of(record) is None and phases.review_left(record) == []
    assert "No grades." in " ".join(handoff(record)["limitations"])
    phases.resolve(record, objection=0, outcome="fixed", why="added", by="agent:q",
                   evidence=[rival.id])  # fmt: skip
    said = {str(p.id): {"answer": p.answer, "reason": p.reason, "closed": p.id == 0, "why": "seen"}
            for p in phases.review_points(record)}  # fmt: skip
    record.append(_doubts((main.id, "A stronger lead."), on=on, goes_on=first.id, checks=said))
    points = phases.review_points(record)
    assert [(p.id, p.closed) for p in points] == [(0, True), (1, False), (2, None)]
    assert phases.review_left(record) == [1, 2]
    phases.resolve(record, objection=1, outcome="limit", why="no grades here", by="agent:q")
    # an answer given since is one the reviewer has not read
    assert phases.review_points(record)[1].closed is None
    assert phases.review_left(record) == [2]
    left = " ".join(handoff(record)["limitations"])
    assert "No rival." not in left and "No grades." in left and "A stronger lead." in left
