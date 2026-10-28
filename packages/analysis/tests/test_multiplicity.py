import pytest

from logos_analysis.multiplicity import holm


def test_holm_adjusts_step_down_and_keeps_the_order_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.6, 0.5]) == [1.0, 1.0]


def test_holm_keeps_the_input_order_and_accepts_an_empty_list():
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert holm([]) == []
