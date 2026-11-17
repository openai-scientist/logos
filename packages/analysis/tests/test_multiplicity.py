import numpy as np
import pytest

from logos_analysis.multiplicity import holm, holm_by_group


def test_holm_adjusts_step_down_and_keeps_the_order_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.6, 0.5]) == [1.0, 1.0]


def test_holm_keeps_the_input_order_and_accepts_an_empty_list():
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert holm([]) == []


def test_holm_by_group_is_holm_when_every_group_holds_one_null():
    p_values = [0.01, 0.04, 0.03, 0.2]
    assert holm_by_group(p_values, ["a", "b", "c", "d"]) == pytest.approx(holm(p_values))
    assert holm_by_group([], []) == []


def test_holm_by_group_divides_by_the_groups_that_still_hold_a_null():
    # Two nulls of group a: the first step divides by the two groups, not by three nulls.
    assert holm_by_group([0.01, 0.02, 0.03], ["a", "a", "b"]) == pytest.approx([0.02, 0.04, 0.04])
    # Once group a has no null left, only group b counts.
    assert holm_by_group([0.001, 0.002, 0.03], ["a", "a", "b"]) == pytest.approx(
        [0.002, 0.004, 0.03]
    )


def test_holm_by_group_refuses_a_p_value_without_a_group():
    with pytest.raises(ValueError, match="group"):
        holm_by_group([0.01, 0.02], ["a"])


def _family_error(adjust, draws: int = 4000, alpha: float = 0.05) -> float:
    """The share of draws in which a true null is rejected, in four groups of two nulls: the
    first kind is true in groups 0 and 1, the second in groups 2 and 3, and the other null of
    each group is false with a tiny p value."""
    rng = np.random.default_rng(20261117)
    true = [(0, 0), (1, 0), (2, 1), (3, 1)]
    wrong = 0
    for _ in range(draws):
        p = {(g, k): 1e-9 for g in range(4) for k in range(2)}
        p.update({cell: float(rng.uniform()) for cell in true})
        adjusted = adjust(p)
        wrong += any(adjusted[cell] < alpha for cell in true)
    return wrong / draws


def _one_family(p: dict) -> dict:
    cells = list(p)
    return dict(
        zip(cells, holm_by_group([p[c] for c in cells], [c[0] for c in cells]), strict=True)
    )


def _two_families(p: dict) -> dict:
    out = {}
    for kind in (0, 1):
        cells = [c for c in p if c[1] == kind]
        out.update(zip(cells, holm([p[c] for c in cells]), strict=True))
    return out


def test_one_step_down_over_both_kinds_of_null_holds_the_familywise_error():
    assert _family_error(_one_family) <= 0.05 + 0.01


def test_two_families_each_held_at_the_level_exceed_it():
    # Positive control: the same draws with a Holm family per kind of null reach about
    # 1 - 0.95 ** 2 = 0.0975, so the bound above can fail.
    assert _family_error(_two_families) > 0.08
