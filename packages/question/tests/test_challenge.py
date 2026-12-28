from logos_data.record import MemoryRecord
from logos_question import challenge, phases
from logos_question.handoff import handoff
from logos_question.objects import (
    Chain,
    Challenge,
    ChallengeCheck,
    ChallengePoint,
    CheckVerdict,
    Critique,
    Decision,
    Hypothesis,
    Objection,
    Question,
    SourceCard,
)
from logos_question.objects import (
    TestPlan as Plan,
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


def _plan():
    return Plan(
        quantity="GPA difference per 10 weekly hours",
        unit="one student",
        rows="the sealed rows",
        supports="a drop beyond the SESOI",
        refutes="a difference inside the SESOI",
        undecided="an interval crossing the SESOI",
        decision="cap working hours if it holds",
    )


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


def test_an_older_challenge_reads_as_the_first_reading_with_its_answers_and_verdicts():
    record, main, hypothesis, _ = _study()
    made = record.append(
        Challenge(state="done", on=challenge.subjects(record), points=[
            ChallengePoint(on=hypothesis.id, text=text, evidence=[main.id])
            for text in ("No rival.", "No plan.", "One paper.")])
    )  # fmt: skip
    for n in (0, 1):
        record.append(Decision(stop="challenge", subject=f"{made.id}#{n}", choice="accepted",
                               by="agent:q", based_on=[made.id]))  # fmt: skip
    record.append(
        ChallengeCheck(challenge=made.id, state="done", answers={"0": "d", "1": "d"}, verdicts=[
            CheckVerdict(index=0, resolved=True, reason="added", evidence=[main.id]),
            CheckVerdict(index=1, resolved=False, reason="still no plan", evidence=[main.id])])
    )  # fmt: skip
    # the review of the finished work, which then did not go on from it
    record.append(_doubts((main.id, "Too strong."), on=challenge.subjects(record)))
    points = phases.review_points(record)
    assert [(p.text, p.answer, p.closed) for p in points] == [
        ("No rival.", "fixed", True), ("No plan.", "fixed", False), ("One paper.", None, None),
        ("Too strong.", None, None),
    ]  # fmt: skip
    assert "still no plan" in points[1].stands


def test_a_hypothesis_hands_design_its_test_plan():
    record, *_ = _study()
    assert "its test" in phases.rows(record, None, {})["hypothesis"].criteria["stated"].why
    record, *_ = _study(test=_plan())
    assert "its test" not in phases.rows(record, None, {})["hypothesis"].criteria["stated"].why
    document = handoff(record, data_version="dv-1")
    assert document["hypotheses"][0]["test"]["quantity"].startswith("GPA difference")


def test_an_older_challenge_asks_nothing_and_a_point_on_a_reworded_question_is_over():
    record, main, hypothesis, _ = _study()
    record.append(Challenge(state="done", on=challenge.subjects(record), points=[
        ChallengePoint(on=main.id, text="Too wide.", evidence=[main.id]),
        ChallengePoint(on=hypothesis.id, text="No rival.", evidence=[main.id])]))  # fmt: skip
    record.append(_doubts((main.id, "A word."), on=challenge.subjects(record)))
    asked = phases.review_left(record)
    assert not [n for n in asked if n < 2]  # the points of the challenge
    record.append(type(main)(**main.model_dump(exclude={"id", "version", "based_on", "text"}),
                             version=2, based_on=[main.id], text="Another question?"))  # fmt: skip
    points = phases.review_points(record)
    assert [p.closed for p in points[:2]] == [True, None]
    left = " ".join(handoff(record)["limitations"])
    assert "Too wide." not in left and "No rival." in left


def test_a_blocker_and_its_number_outlive_a_reading_with_no_independent_reviewer():
    record, main, _, _ = _study()
    on = phases.subjects(record)
    first = record.append(Critique(state="done", on=on, objections=[
        Objection(subject=main.id, text="Above the design.", evidence=[main.id],
                  rule="claim_above_evidence", clear_when="it is lowered")]))  # fmt: skip
    alone = record.append(Critique(state="not_independent", on=on, goes_on=first.id))
    assert [b["id"] for b in phases.open_blockers(record)] == [0] == phases.review_left(record)
    record.append(_doubts((main.id, "Another."), on=on, goes_on=alone.id))
    assert [p.text for p in phases.review_points(record)] == ["Above the design.", "Another."]
