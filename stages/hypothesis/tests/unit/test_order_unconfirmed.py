"""A column tied to the outcome with no confirmed order stays listed, labelled, after the rest."""

from typing import Any

from logos_hypothesis import exposure_listing

ROWS = [
    {"column": "bonus", "role": "covariate"},
    {"column": "study_hours", "role": "exposure"},
    {"column": "coffee_cups", "role": "exposure"},
    {"column": "exam_score", "role": "outcome"},
]
FINDING = {
    "id": "order_unconfirmed:exam_score:bonus",
    "check_id": "order_unconfirmed",
    "category": "plausibility",
    "columns": ["exam_score", "bonus"],
}


def _timeline(**tiers: str) -> dict[str, Any]:
    return {
        "tiers": ["before", "concurrent", "after"],
        "columns": {
            column: {"value": tier, "source": "codebook", "status": "confirmed"}
            for column, tier in tiers.items()
        },
    }


def _listing(findings: list[dict[str, Any]], timeline: dict[str, Any] | None = None):
    # a split with an exploration part: the dataset stage judged leakage, so no column is unjudged
    split = {"fractions": {"exploration": 0.3, "confirmation": 0.7}}
    snapshot = {"dictionary": ROWS, "findings": findings, "timeline": timeline, "split": split}
    return exposure_listing.build(snapshot, [], ["exam_score"])


def test_the_column_stays_a_candidate_with_a_note_and_goes_after_the_others():
    found = _listing([FINDING])
    assert [e["column"] for e in found] == ["study_hours", "coffee_cups", "exam_score", "bonus"]
    bonus = found[-1]
    assert bonus["state"] == "candidate"
    assert bonus["note"] == "order unconfirmed against exam_score"


def test_without_the_finding_the_column_keeps_its_place_and_has_no_note():  # positive control
    found = _listing([])
    assert [e["column"] for e in found][0] == "bonus"
    assert all("note" not in e for e in found)


def test_the_note_goes_when_the_timeline_confirms_the_column_comes_first():
    confirmed = _timeline(bonus="before", exam_score="concurrent")
    found = _listing([FINDING], confirmed)
    assert found[0]["column"] == "bonus" and "note" not in found[0]


def test_a_timeline_that_does_not_confirm_the_order_keeps_the_note():
    guessed = _timeline(bonus="before", exam_score="concurrent")
    guessed["columns"]["bonus"]["status"] = "proposed"
    assert "note" in _listing([FINDING], guessed)[-1]


def test_the_question_and_the_record_show_the_note():
    found = _listing([FINDING])
    asked = exposure_listing.question_lines(found, 500)[0]
    assert "bonus (order unconfirmed against exam_score)" in asked
    assert any("bonus (order unconfirmed" in line for line in exposure_listing.record_lines(found))


def test_a_column_already_left_out_for_coming_after_the_outcome_gets_no_note():
    late = _timeline(bonus="after", exam_score="concurrent")
    bonus = next(e for e in _listing([FINDING], late) if e["column"] == "bonus")
    assert bonus["state"] == "left_out" and "note" not in bonus
