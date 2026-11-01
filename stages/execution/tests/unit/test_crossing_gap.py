import numpy as np
import pytest

from logos_execution.exploration import crossing_gap
from tests.data.builders import clustered, survey


def test_units_with_rows_in_two_parts_are_counted():
    frame = clustered(1, clusters=10, size=6)
    labels = np.zeros(len(frame), dtype=int)
    labels[frame["school_id"].to_numpy() >= 5] = 1  # whole units on each side
    assert crossing_gap(frame, labels) is None
    labels[0] = 1  # one row of unit 0 is on the other side
    labels[30] = 0  # and one row of unit 5
    gap = crossing_gap(frame, labels)
    assert gap is not None
    assert gap.startswith("2 of 10 units of school_id have rows in more than one part")


def test_a_table_without_a_repeated_unit_has_no_gap():
    frame = survey(n=100, seed=2)
    assert crossing_gap(frame, np.arange(100) % 2) is None
    assert crossing_gap(frame.assign(row_id=np.arange(100)), np.arange(100) % 2) is None


@pytest.mark.parametrize("parts", [1, 3])
def test_every_unit_in_every_part_is_a_gap(parts):
    frame = clustered(3, clusters=8, size=6)
    labels = np.tile(np.arange(parts), len(frame))[: len(frame)]
    gap = crossing_gap(frame, labels)
    assert (gap is None) == (parts == 1)
    if gap:
        assert gap.startswith("8 of 8 units")
