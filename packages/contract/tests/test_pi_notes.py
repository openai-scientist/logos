from logos_contract import (
    note_refusal,
)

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
