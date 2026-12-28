"""One reading of a review's point for the four Workspaces: a point answered in one is answered in
all, and only a broken integrity rule nobody settled stops a handoff."""

import pytest

from logos_data.review import ReviewFinding, failures, gave_up, open_blockers, standing

RULE = {"rule": "provenance", "clear_when": "the quote is on the page"}


@pytest.mark.parametrize(
    ("said", "stops", "asks"),
    [
        ({}, False, False),
        ({"severity": "high"}, False, True),  # heavy, no rule: an answer or a limitation, no stop
        (RULE, True, True),
        ({"rule": "provenance"}, False, False),  # nothing says what clears it
        (RULE | {"outcome": "fixed"}, False, False),
        (RULE | {"outcome": "confirmed"}, True, True),
        (RULE | {"outcome": "confirmed", "needs": "a later period"}, False, False),
    ],
)
def test_what_stops_and_what_asks(said, stops, asks):
    point = ReviewFinding(index=0, text="x", **said)
    assert (point.stops, point.asks) == (stops, asks)
    assert bool(open_blockers([point])) is stops


def test_a_review_that_failed_twice_in_a_row_is_given_up():
    assert not gave_up(failures(["failed", "done", "failed"]))
    assert gave_up(failures(["done", "failed", "failed"]))


@pytest.mark.parametrize(
    ("ends", "changed", "state"),
    [
        ([], False, None),
        (["failed"], False, "failed"),
        (["failed", "failed"], False, "unavailable"),
        (["unavailable"], True, "unavailable"),  # an older record
        (["done", "failed", "failed"], False, "done"),  # it still reads what it read
        (["done"], True, "stale"),
        (["done", "failed"], True, "stale"),  # one failure does not hide the change
        (["done", "failed", "failed"], True, "unavailable"),
        (["failed", "failed", "not_independent"], True, "stale"),
    ],
)
def test_how_a_review_stands_after_a_change_and_failed_attempts(ends, changed, state):
    assert standing(ends, changed) == state
