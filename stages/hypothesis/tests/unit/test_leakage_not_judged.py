"""A column whose leakage the dataset stage could not look for is not read as clean: it stays
listed with a note, after the columns it judged."""

from typing import Any

from logos_hypothesis import exposure_listing, snapshot_view

ROWS = [
    {"column": "bonus", "role": "covariate"},
    {"column": "study_hours", "role": "exposure"},
    {"column": "exam_score", "role": "outcome"},
]
FLAG = {"kind": "leakage_flag", "columns": ["bonus"], "flag": "predicts exam_score"}
JUDGED = {"kind": "three_way", "fractions": {"exploration": 0.3, "confirmation": 0.7}}
NO_EXPLORATION = {"kind": "two_way", "fractions": {"confirmation": 0.85, "reserve": 0.15}}


def _listing(split: dict[str, Any] | None, checks: list[dict[str, Any]] | None = None):
    snapshot = {"dictionary": ROWS, "split": split or {}, "data_checks": checks or []}
    return exposure_listing.build(snapshot, [], ["exam_score"])


def test_leakage_not_judged_labels_every_listed_candidate():
    found = _listing(NO_EXPLORATION)
    candidates = [e for e in found if e["state"] == "candidate"]
    assert candidates and all(e["note"] == "leakage not judged" for e in candidates)
    assert all(e["state"] == "left_out" or "note" in e for e in found)


def test_no_split_at_all_is_also_not_judged():
    assert snapshot_view.leakage_judged({"split": {}}) is False
    unjudged = [e for e in _listing(None) if e["state"] != "left_out"]
    assert unjudged and all(e["note"] == "leakage not judged" for e in unjudged)


def test_judged_and_clean_has_no_label_and_keeps_its_place():  # positive control
    found = _listing(JUDGED)
    assert [e["column"] for e in found] == ["bonus", "study_hours", "exam_score"]
    assert all("note" not in e for e in found)


def test_a_flag_is_left_out_as_before_whether_or_not_the_rest_was_judged():
    flagged = next(e for e in _listing(JUDGED, [FLAG]) if e["column"] == "bonus")
    assert flagged["state"] == "left_out" and flagged["why"] == "flagged as possible leakage"
    assert snapshot_view.leaking({"data_checks": [FLAG]}) == {"bonus"}


def test_the_label_reaches_the_researchers_question_and_the_record():
    found = _listing(NO_EXPLORATION)
    asked = exposure_listing.question_lines(found, 500)[0]
    assert "bonus (leakage not judged)" in asked
    record = exposure_listing.record_lines(found)
    assert any("bonus (leakage not judged)" in line for line in record)
