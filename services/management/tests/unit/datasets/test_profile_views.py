"""A seal on a column already seen in the upload profile says so in the Study Record."""

from datetime import UTC, datetime

from management.datasets.profile_views import pre_seal_note


def test_the_note_names_the_column_who_saw_it_and_when():
    first = datetime(2026, 12, 19, 8, 0, tzinfo=UTC)
    note = pre_seal_note("churn_next_30d", {"people": 2, "first_viewed_at": first})

    assert note["column"] == "churn_next_30d" and note["people"] == 2
    assert note["first_viewed_at"] == first.isoformat()
    assert "2 people" in note["summary"] and "before this seal" in note["summary"]


def test_one_viewer_reads_as_one_person():
    assert "1 person" in pre_seal_note("y", {"people": 1, "first_viewed_at": None})["summary"]
