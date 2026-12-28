from logos_data.record import MemoryRecord
from logos_question import challenge, phases
from logos_question.handoff import handoff
from logos_question.objects import (
    Chain,
    Challenge,
    ChallengeCheck,
    ChallengePoint,
    CheckVerdict,
    Hypothesis,
    Question,
    Score,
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


def _scores(record, main, skip=()):
    """A score on every subject of the challenge but the question, citing the question."""
    return [
        Score(on=i, data=6, literature=5, testable=7, purpose=8, novelty=4, evidence=[main.id],
              why="grounded in the kept study")
        for i in challenge.subjects(record)
        if i != main.id and i not in skip
    ]  # fmt: skip


def _state(record, name):
    return phases.rows(record, None, {})["hypothesis"].criteria[name].state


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


def test_the_challenge_is_open_until_asked_and_then_until_every_point_is_answered():
    record, main, hypothesis, rival = _study()
    assert _state(record, "challenged") == "fail"
    points, aside = challenge.kept(
        record,
        [
            ChallengePoint(on=hypothesis.id, text="No rival for selection.", evidence=[main.id]),
            ChallengePoint(on=main.id, text="A stronger lead.", evidence=["lead:none"]),
        ],
        None,
    )
    assert len(points) == 1 and len(aside) == 1
    made = record.append(
        Challenge(state="done", model="critic", on=challenge.subjects(record), points=points,
                  scores=_scores(record, main), set_aside=aside)
    )  # fmt: skip
    assert challenge.subjects(record) == [main.id, hypothesis.id, rival.id]
    assert _state(record, "challenged") == "fail"
    added = record.append(
        Hypothesis(question=main.id, form="effect", statement="Selection into work.",
                   refuted_if="Inside the SESOI.", rival=True, rival_prediction="No gap once "
                   "prior GPA is held", look="before", proposed_by="agent:q",
                   chain=Chain(theory="Selection", theory_grounds=["sourcecard-1"],
                               mechanism="Weaker students choose work"))
    )  # fmt: skip
    first = challenge.answer(record, 0, "accepted", "added a selection rival",
                             [hypothesis.id, added.id], "agent:q")  # fmt: skip
    assert challenge.unanswered(record, made) == []
    # answered is not resolved: the reviewer rereads the answers
    assert _state(record, "challenged") == "fail"
    assert challenge.left_open(record)[0].startswith("The challenge's 1 answered points were not")
    record.append(
        ChallengeCheck(challenge=made.id, state="done", model="critic",
                       answers=challenge.answered_now(record, made),
                       verdicts=[CheckVerdict(index=0, resolved=False, reason="the rival has "
                                              "no test plan", evidence=[added.id])])
    )  # fmt: skip
    # a point the reviewer does not find resolved holds the phase, and is a limit if left open
    assert _state(record, "challenged") == "fail"
    (left,) = challenge.left_open(record)
    assert "not resolved: No rival for selection." in left and "no test plan" in left
    # a new answer waits for its own recheck
    again = challenge.answer(record, 0, "accepted", "gave the rival its plan",
                             [hypothesis.id, added.id], "agent:q")  # fmt: skip
    assert again.id != first.id and _state(record, "challenged") == "fail"
    record.append(
        ChallengeCheck(challenge=made.id, state="done", model="critic",
                       answers=challenge.answered_now(record, made),
                       verdicts=[CheckVerdict(index=0, resolved=True, reason="the rival has its "
                                              "own test now", evidence=[added.id])])
    )  # fmt: skip
    assert _state(record, "challenged") == "pass" and challenge.left_open(record) == []


def test_a_point_that_could_not_change_the_answer_asks_nothing_and_travels_as_a_limitation():
    record, main, hypothesis, _ = _study()
    record.append(
        Challenge(state="done", model="critic", on=challenge.subjects(record),
                  scores=_scores(record, main),
                  points=[ChallengePoint(on=hypothesis.id, text="A plainer name exists.",
                                         evidence=[main.id], severity="low")])
    )  # fmt: skip
    assert _state(record, "challenged") == "pass"
    (left,) = challenge.left_open(record)
    assert "not answered: A plainer name exists." in left


def test_no_independent_reviewer_is_not_applicable_and_no_main_question_is_unknown():
    record, *_ = _study(chosen=False)
    assert _state(record, "challenged") == "unknown"
    record, main, *_ = _study()
    record.append(Challenge(state="not_independent", reason="no critic model", on=[main.id]))
    assert _state(record, "challenged") == "na"


def test_a_hypothesis_hands_design_its_test_plan():
    record, *_ = _study()
    assert _state(record, "tested") == "fail"
    record, *_ = _study(test=_plan())
    assert _state(record, "tested") == "pass"
    document = handoff(record, data_version="dv-1")
    assert document["hypotheses"][0]["test"]["quantity"].startswith("GPA difference")


def test_a_challenge_that_scored_nothing_keeps_the_phase_open_until_every_subject_is_scored():
    record, main, hypothesis, rival = _study()
    on = challenge.subjects(record)
    record.append(Challenge(state="done", model="critic", on=on))
    assert _state(record, "challenged") == "fail"
    record.append(Challenge(state="done", model="critic", on=on,
                            scores=_scores(record, main, skip={rival.id})))  # fmt: skip
    assert challenge.unscored(record, challenge.latest(record)) == [rival.id]
    assert _state(record, "challenged") == "fail"
    record.append(Challenge(state="done", model="critic", on=on, scores=_scores(record, main)))
    assert challenge.unscored(record, challenge.latest(record)) == []
    assert _state(record, "challenged") == "pass"
    assert challenge.score_of(record, hypothesis.id).testable == 7


def test_the_questions_are_challenged_before_the_choice_and_not_reopened_after_it():
    record, main, hypothesis, rival = _study(chosen=False)
    assert challenge.stage_of(record) == "questions"
    assert challenge.subjects(record) == [main.id]
    point = ChallengePoint(on=main.id, text="No customer id: rows are not independent.",
                           evidence=[main.id], change="Limit the claim to rows.")  # fmt: skip
    record.append(Challenge(stage="questions", state="done", model="critic", on=[main.id],
                            points=[point]))  # fmt: skip
    # the choice of the main question follows; its hypotheses are then challenged alone
    chosen = record.append(main.model_copy(update={"chosen_by": "person:dat"}))
    assert challenge.stage_of(record) == "hypotheses" and challenge.settled(record)
    assert chosen.id not in challenge.subjects(record)
    assert hypothesis.id in challenge.subjects(record)
    # the challenge before the choice is not the hypotheses' challenge
    assert challenge.latest(record) is None
    assert _state(record, "challenged") == "fail"
    kept, aside = challenge.kept(record, [point], None)
    assert kept == [] and "challenged before the researcher chose it" in aside[0]
