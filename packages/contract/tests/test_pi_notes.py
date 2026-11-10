import pytest
from pydantic import ValidationError

from logos_contract import (
    NOTE_MAX_CHARS,
    ConsultationResult,
    NextStepProposal,
    PIDecision,
    note_refusal,
)
from logos_contract.handoff import NextStepKind

CLAIM = "remote_work|job_satisfaction|>0"


def test_a_digit_is_allowed_only_inside_a_token():
    assert "digit" in note_refusal("the effect is 0.4", [], [])
    assert "digit" in note_refusal("{{record:r-1}} had 3 cases", ["r-1"], [])
    assert note_refusal("see {{record:r-1}} and {{claim:" + CLAIM + "}}", ["r-1"], [CLAIM]) is None
    assert note_refusal("a subgroup looked different", [], []) is None


def test_a_token_must_name_a_known_record_or_claim():
    assert "record:r-2" in note_refusal("see {{record:r-2}}", ["r-1"], [CLAIM])
    assert "claim:other" in note_refusal("see {{claim:other}}", ["r-1"], [CLAIM])
    # a claim key is not a record id, and the old form is no token
    assert note_refusal("see {{record:" + CLAIM + "}}", ["r-1"], [CLAIM]) is not None
    assert note_refusal("see {{ref:rx}}", [], []) is None


def test_an_empty_or_long_note_is_refused():
    assert note_refusal("  ", [], []) == "the note is empty"
    assert str(NOTE_MAX_CHARS) in note_refusal("x" * (NOTE_MAX_CHARS + 1), [], [])
    assert note_refusal("x" * NOTE_MAX_CHARS, [], []) is None


def test_a_proposal_names_at_least_one_claim_key():
    ok = NextStepProposal(question="q?", claim_keys=[CLAIM], next_step=NextStepKind.replicate)
    assert ok.known_risks == [] and ok.reason == ""
    with pytest.raises(ValidationError):
        NextStepProposal(question="q?", claim_keys=[], next_step=NextStepKind.replicate)
    with pytest.raises(ValidationError):
        NextStepProposal(question="q?", claim_keys=[CLAIM], next_step="stop")


def test_a_result_carries_the_proposal_and_an_old_result_has_none():
    proposal = NextStepProposal(question="q?", claim_keys=[CLAIM], next_step="write_paper")
    decided = ConsultationResult(
        consultation_id="c",
        status="decided",
        decision=PIDecision(action="accept"),
        proposal=proposal,
    )
    assert ConsultationResult.model_validate(decided.model_dump(mode="json")).proposal == proposal
    old = decided.model_dump(mode="json")
    old.pop("proposal")
    assert ConsultationResult.model_validate(old).proposal is None
