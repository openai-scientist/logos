"""A section is planned along the venue's moves: an obligatory step is always done, and the plan
says whether it does each other step, and why; a plan that weighs one move far over one the
genre expects is a point for the reviewer to look at, never a fault."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from logos_writing.bank.mapping import (
    abstract_moves,
    abstract_step_problems,
    section_steps,
    step_choice_problems,
)
from logos_writing.paper import ParagraphContract, StepChoice
from logos_writing.steps.bank_writing import move_weight

BLUEPRINTS = Path(__file__).parent / "fixtures" / "writing_bank" / "blueprints-2026.11.12.json.gz"


def _blueprint(context_id: str = "pt.ieee-access.empirical") -> dict:
    return json.loads(gzip.decompress(BLUEPRINTS.read_bytes()))[context_id]["blueprint"]


DISCUSSION = ["answer", "comparison", "strengths", "implications", "open_questions"]


def test_a_section_is_given_the_venues_steps_its_moves_can_do_with_their_expectation():
    found = {v["step"]: v for v in section_steps("discussion", DISCUSSION, _blueprint())}
    assert found["discussion.m2.s1"]["expectation"] == "obligatory"
    assert found["discussion.m2.s3"]["expectation"] == "conventional"
    assert found["discussion.m2.s3"]["name"] == "Address unexpected results"


def _choice(step, take=True):
    return StepChoice(step=step, take=take, reason="the record has an unexpected result")


def test_every_step_that_is_not_obligatory_needs_a_choice_with_its_reason():
    venue = section_steps("discussion", DISCUSSION, _blueprint())
    others = [v["step"] for v in venue if v["expectation"] != "obligatory"]
    assert step_choice_problems(venue, [_choice(s) for s in others]) == []
    missing = step_choice_problems(venue, [_choice(s) for s in others[1:]])
    assert len(missing) == 1 and others[0] in missing[0]


def test_an_obligatory_step_is_never_left_out_and_a_step_of_another_section_is_refused():
    venue = section_steps("discussion", DISCUSSION, _blueprint())
    others = [_choice(v["step"]) for v in venue if v["expectation"] != "obligatory"]
    left = step_choice_problems(venue, [*others, _choice("discussion.m2.s1", take=False)])
    assert any("obligatory" in p for p in left)
    assert any("not one of" in p for p in step_choice_problems(venue, [_choice("x.m1.s1")]))


def test_the_abstract_does_a_step_per_sentence_and_every_obligatory_one():
    moves = abstract_moves(_blueprint())
    assert [m["move"] for m in moves][:2] == ["abstract.m1", "abstract.m2"]
    full = ["abstract.m1.s1", "abstract.m2.s1", "abstract.m3.s1", "abstract.m4.s1"]
    assert abstract_step_problems(moves, full, 4) == []
    short = abstract_step_problems(moves, full[:3], 4)
    assert any("one per sentence" in p for p in short)
    assert any("abstract.m4.s1" in p for p in short)


def _paragraph(pid, moves):
    return ParagraphContract.model_validate(
        {"paragraph_id": pid, "job": "j", "moves": moves, "sentences": [{"role": "topic"}]}
    )


def test_a_discussion_that_bounds_its_claims_far_more_than_it_explains_them_is_looked_at():
    bounded = [_paragraph(f"discussion-{n}", ["strengths"]) for n in range(2, 8)]
    plan = [_paragraph("discussion-1", ["answer"]), *bounded]
    found = move_weight(_blueprint(), plan)
    assert found and found[0][0] == "discussion" and "discussion.m2" in found[0][1]
    balanced = [_paragraph("discussion-1", ["answer"]), _paragraph("discussion-2", ["strengths"])]
    assert move_weight(_blueprint(), balanced) == []
