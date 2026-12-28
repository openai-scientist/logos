from logos_data.record import MemoryRecord
from logos_question import challenge, phases
from logos_question.handoff import handoff
from logos_question.objects import (
    Chain,
    Challenge,
    ChallengeCheck,
    ChallengePoint,
    CheckVerdict,
    Decision,
    Hypothesis,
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


def test_a_challenge_is_owed_no_answer_and_a_point_on_work_that_still_stands_is_a_limitation():
    record, main, hypothesis, rival = _study()
    assert challenge.subjects(record) == [main.id, hypothesis.id, rival.id]
    points, aside = challenge.kept(
        record,
        [
            ChallengePoint(on=hypothesis.id, text="No rival for selection.", evidence=[main.id]),
            ChallengePoint(on=rival.id, text="Prior grades are missing.", evidence=[main.id]),
            ChallengePoint(on=main.id, text="A stronger lead.", evidence=["lead:none"]),
        ],
        None,
    )
    assert len(points) == 2 and "cites nothing" in aside[0]
    record.append(Challenge(state="done", on=challenge.subjects(record), points=points))
    assert "challenge" not in " ".join(
        w["tool"] or "" for w in phases.rows(record, None, {})["hypothesis"].work
    )
    record.append(
        Hypothesis(**hypothesis.model_dump(exclude={"id", "version", "based_on", "statement"}),
                   version=2, based_on=[hypothesis.id], statement="Among full-time students.")
    )  # fmt: skip
    (left,) = challenge.left_open(record)
    assert rival.id in left and "Prior grades are missing." in left


def test_an_older_challenge_keeps_the_verdict_its_recheck_gave():
    record, main, hypothesis, _ = _study()
    made = record.append(
        Challenge(state="done", on=challenge.subjects(record), points=[
            ChallengePoint(on=hypothesis.id, text=text, evidence=[main.id])
            for text in ("No rival.", "No plan.")])
    )  # fmt: skip
    for n in (0, 1):
        record.append(Decision(stop=challenge.STOP, subject=f"{made.id}#{n}", choice="accepted",
                               by="agent:q", based_on=[made.id]))  # fmt: skip
    record.append(
        ChallengeCheck(challenge=made.id, state="done", answers={"0": "d", "1": "d"}, verdicts=[
            CheckVerdict(index=0, resolved=True, reason="added", evidence=[main.id]),
            CheckVerdict(index=1, resolved=False, reason="still no plan", evidence=[main.id])])
    )  # fmt: skip
    (left,) = challenge.left_open(record)
    assert "No plan." in left and "still no plan" in left


def test_a_hypothesis_hands_design_its_test_plan():
    record, *_ = _study()
    assert "its test" in phases.rows(record, None, {})["hypothesis"].criteria["stated"].why
    record, *_ = _study(test=_plan())
    assert "its test" not in phases.rows(record, None, {})["hypothesis"].criteria["stated"].why
    document = handoff(record, data_version="dv-1")
    assert document["hypotheses"][0]["test"]["quantity"].startswith("GPA difference")


def test_a_point_made_before_the_choice_stands_on_the_question_chosen():
    record, main, *_ = _study(chosen=False)
    assert challenge.stage_of(record) == "questions"
    point = ChallengePoint(on=main.id, text="No customer id: rows are not independent.",
                           evidence=[main.id], change="Limit the claim to rows.")  # fmt: skip
    record.append(Challenge(stage="questions", state="done", on=[main.id], points=[point]))
    chosen = record.append(
        Question(**main.model_dump(exclude={"id", "chosen_by"}), chosen_by="person:dat")
    )
    assert chosen.id != main.id and "No customer id" in challenge.left_open(record)[0]


def test_a_point_nobody_answered_stays_until_what_it_is_on_changes_in_meaning():
    record, main, hypothesis, rival = _study()
    record.append(Challenge(state="done", on=challenge.subjects(record), points=[
        ChallengePoint(on=on, text=text, evidence=[main.id])
        for on, text in (("pattern-1", "A stronger lead."), (main.id, "Rows repeat clients."),
                         (hypothesis.id, "It rests on one paper."), (rival.id, "Not testable."))
    ]))  # fmt: skip

    def revised(item, **changes):
        kept = item.model_dump(exclude={"id", "version", "based_on", *changes})
        return record.append(type(item)(**kept, **changes, version=item.version + 1,
                                        based_on=[*item.based_on, item.id]))  # fmt: skip

    asked = revised(main, threats=["selection"], rivals=["season"])
    revised(hypothesis, reasoning=["said more plainly"])
    left = " ".join(challenge.left_open(record))
    assert all(text in left for text in ("stronger lead", "repeat clients", "one paper"))
    revised(asked, unit="one client")
    revised(rival, statement="Students with low grades take jobs.")
    left = " ".join(challenge.left_open(record))
    assert "repeat clients" not in left and "Not testable" not in left
    assert "stronger lead" in left and "one paper" in left
