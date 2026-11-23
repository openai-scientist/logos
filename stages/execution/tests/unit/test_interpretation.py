"""The reading of each main result: one model call, checked part by part by code. No verdict,
grade or next step reads the object."""

import pytest

from logos_execution.tools.interpret import (
    KINDS,
    STRENGTH,
    Reading,
    _Answer,
    _found,
    answer_problems,
    facts_of,
    mains,
    records_of,
)
from tests.support import world


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """A run after the unseal and one confirmed candidate."""
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("interpretation")))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    return ctx, ws


def good_answer(ws) -> dict:
    """A valid answer built from the records of the run: one live explanation for each
    hypothesis, the other parts left out with a reason."""
    records = records_of(ws)
    return {
        "readings": [
            {
                "hypothesis_id": h["id"],
                "explanations": [
                    {
                        "kind": KINDS[0],
                        "tag": "speculation",
                        "statement": f"A {KINDS[0]} story could be behind {h['id']}.",
                        "support": "The main result fits it.",
                        "against": "Nothing in this run.",
                        "test": f"Compare the {KINDS[0]} story with the others.",
                        "refs": [sorted(records[h["id"]])[0]],
                    }
                ],
                "left_out": {
                    "rests_on": "nothing",
                    "size": "nothing",
                    "against_known": "no cards",
                    "would_change": "nothing",
                },
            }
            for h, _ in mains(ws)
        ],
    }


def problems_of(ws, raw: dict, assessment: str | None = None) -> list[str]:
    hypotheses = [{**h, "assessment": assessment} for h, _ in mains(ws)]
    return answer_problems(_Answer.model_validate(raw), hypotheses, records_of(ws), facts_of(ws))


def test_a_digit_stands_only_inside_a_mark_of_a_fact_of_the_hypothesis(done):
    _, ws = done
    hid = mains(ws)[0][0]["id"]
    key = next(iter(facts_of(ws)[hid]))
    raw = good_answer(ws)
    explanation = raw["readings"][0]["explanations"][0]

    explanation["statement"] = f"The gap of {{{{{key}}}}} could be {hid}-main alone."
    assert problems_of(ws, raw) == []  # a mark and an id hold digits and pass

    explanation["statement"] = "The gap of 0.4 could be chance."
    assert any("number outside a mark" in p for p in problems_of(ws, raw))

    explanation["statement"] = "The gap of {{v.H9.value}} could be chance."
    assert any("not in the task" in p for p in problems_of(ws, raw))


@pytest.mark.parametrize(
    ("assessment", "word", "refused"),
    [
        ("exploratory", "confirmed", True),
        ("inconclusive", "supported", True),
        ("exploratory", "not confirmed", False),
        ("exploratory", "unsupported", False),
        ("supported", "supported", False),  # control: a claim that is supported may say so
        ("exploratory", "được xác nhận", True),
        ("exploratory", "chưa được xác nhận", False),
        ("supported", "được ủng hộ", False),  # control in Vietnamese
        ("exploratory", "chứng minh", True),
        ("exploratory", "proves", True),
        ("supported", "proves", True),  # proof is more than any assessment
        ("supported", "chưa chứng minh", False),
        ("exploratory", "not proven", False),
    ],
)
def test_a_statement_claims_no_more_than_the_claim_assessment(done, assessment, word, refused):
    _, ws = done
    raw = good_answer(ws)
    raw["readings"][0]["explanations"][0]["statement"] = f"The gap is {word} by this run."
    hypotheses = [{**h, "assessment": assessment} for h, _ in mains(ws)]
    subject = Reading(_Answer.model_validate(raw), hypotheses, records_of(ws), facts_of(ws))
    assert any(f.rule == STRENGTH for f in _found(subject)) is refused
