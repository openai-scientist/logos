"""A cell of fewer than ``min_cell`` rows keeps its count only: its statistics are withheld."""

from logos_agent import CellDisclosure


def test_a_cell_of_one_row_keeps_its_count_and_withholds_its_statistics():
    checked = CellDisclosure(min_cell=5).check({"n": 1, "max": 81.5, "mean": 81.5})
    assert checked == {"n": 1}


def test_a_group_large_enough_shows_and_a_small_one_beside_it_does_not():
    checked = CellDisclosure(min_cell=5).check(
        {"big": {"n": 40, "mean": 12.5, "max": 30.0}, "small": {"n": 4, "max": 99.0}},
        allowed=frozenset({"big", "small"}),
    )
    assert checked == {"big": {"n": 40, "mean": 12.5, "max": 30.0}, "small": {"n": 4}}


def test_the_count_of_an_empty_cell_and_a_cell_at_min_cell_show():
    disclosure = CellDisclosure(min_cell=5)
    assert disclosure.check({"n": 0, "mean": None}) == {"n": 0, "mean": None}
    assert disclosure.check({"n": 5, "max": 3.0}) == {"n": 5, "max": 3.0}
