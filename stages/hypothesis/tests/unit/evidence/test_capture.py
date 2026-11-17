"""The coverage of the search: hits and eligible records per source, their overlap, and Chapman's
capture-recapture estimate of the eligible records no source found."""

import pytest

from logos_hypothesis.evidence.capture import chapman


def test_chapman_against_hand_computed_values() -> None:
    # (10 + 1)(8 + 1) / (5 + 1) - 1 = 99 / 6 - 1 = 15.5
    assert chapman(10, 8, 5) == pytest.approx(15.5)
    # full overlap: (6 + 1)(6 + 1) / (6 + 1) - 1 = 6, all eligible records were found
    assert chapman(6, 6, 6) == pytest.approx(6.0)
    # no overlap: not defined
    assert chapman(3, 4, 0) is None
    with pytest.raises(ValueError):
        chapman(2, 5, 3)
