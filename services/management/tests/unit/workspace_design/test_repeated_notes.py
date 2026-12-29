"""A second review that repeats an earlier point of level one does not ask it twice."""

from management.workspace.design.service import fresh_notes

KEPT = {
    "id": "critic:3",
    "ref": "Leakage checklist L1.2; data limitations",
    "text": "Repeated student_id values are unresolved, yet the random sealed split may place rows "
    "from one student on both sides and the estimand treats one row as one unit. Verify the unit "
    "and keep all rows for each student on one side of every split, or explicitly analyze "
    "repeated observations.",
    "blocking": True,
}
AGAIN = {
    **KEPT,
    "id": "critic:x:3",
    "text": "Repeated student_id values remain unresolved while the random sealed split can "
    "separate rows from one student, contrary to the one-row unit. Verify the unit and keep each "
    "student's rows on one side of every split, or explicitly model repeated observations.",
}


def test_the_same_point_in_other_words_is_kept_once():
    assert fresh_notes([AGAIN], [KEPT]) == []


def test_another_point_stays():
    scaled = {**AGAIN, "text": "Scaling is fitted on the whole table before folds are made."}
    advice = {**AGAIN, "blocking": False}
    other_rule = {**AGAIN, "ref": "Leakage checklist L3.2"}
    assert fresh_notes([scaled, advice, other_rule], [KEPT]) == [scaled, advice, other_rule]
