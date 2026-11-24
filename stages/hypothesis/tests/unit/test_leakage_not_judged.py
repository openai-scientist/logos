"""A column whose leakage the dataset stage could not look for is not read as clean: it stays
listed with a note, after the columns it judged."""

from typing import Any

from logos_hypothesis import exposure_listing

ROWS = [
    {"column": "bonus", "role": "covariate"},
    {"column": "study_hours", "role": "exposure"},
    {"column": "exam_score", "role": "outcome"},
]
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


def test_judged_and_clean_has_no_label_and_keeps_its_place():  # positive control
    found = _listing(JUDGED)
    assert [e["column"] for e in found] == ["bonus", "study_hours", "exam_score"]
    assert all("note" not in e for e in found)
