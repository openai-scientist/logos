"""What a cell shows at the two edges of the small-cell rule: no row, and ``min_cell`` rows."""

from logos_agent import CellDisclosure


def test_the_count_of_an_empty_cell_and_a_cell_at_min_cell_show():
    disclosure = CellDisclosure(min_cell=5)
    assert disclosure.check({"n": 0, "mean": None}) == {"n": 0, "mean": None}
    assert disclosure.check({"n": 5, "max": 3.0}) == {"n": 5, "max": 3.0}
