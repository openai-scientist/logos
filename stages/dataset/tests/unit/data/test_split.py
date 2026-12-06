import pytest
from logos_contract.handoff import SplitKind
from logos_tables.power import normal_two_group_mde, normal_two_group_rows

from logos_dataset.data.split import decide_split

ARGS = {
    "exploration_fraction": 0.2,
    "reserve_fraction": 0.2,
    "min_rows": 100,
    "effect_size": 0.2,
    "alpha": 0.05,
    "power": 0.8,
}


def test_required_n_small_effect():
    assert normal_two_group_rows(0.2, 0.05, 0.8) == 786


def test_the_effect_two_groups_can_show_agrees_with_the_rows_two_equal_groups_need():
    assert normal_two_group_mde(393, 393, 0.05, 0.8) == pytest.approx(0.2, abs=0.001)
    assert normal_two_group_mde(50, 950, 0.05, 0.8) == pytest.approx(0.4065, abs=0.001)


def test_a_count_of_complete_rows_under_min_cell_is_not_printed():
    d = decide_split(1000, 3, False, **ARGS, min_cell=5)
    assert "fewer than 5 of 1000" in d.reason and "3 of" not in d.reason
    assert "50 of 1000" in decide_split(1000, 50, False, **ARGS, min_cell=5).reason


USUAL = {**ARGS, "exploration_fraction": 0.3, "reserve_fraction": 0.15, "keep_exploration": True}


def test_a_usual_run_has_three_parts_while_the_confirmation_part_keeps_its_power():
    d = decide_split(1_500, 1_500, False, **USUAL)  # 825 >= 786
    assert d.kind == SplitKind.three_way and d.code is None
    assert d.fractions["exploration"] == 0.3 and d.fractions["reserve"] == 0.15
    assert d.sizes["confirmation"] >= d.required_n


def test_a_small_table_keeps_its_exploration_part_and_flags_the_power_it_costs():
    d = decide_split(649, 649, False, **USUAL)  # 454 < 786
    assert d.kind == SplitKind.two_way and d.code == "underpowered"
    assert d.fractions == {"exploration": 0.3, "confirmation": 0.7}
    assert "reserve" not in d.sizes and d.sizes["exploration"] > 0


@pytest.mark.parametrize(
    ("arms", "need"),
    [(None, 786), ((50, 50), 786), ((39, 649), 3670)],  # the control: equal arms are unchanged
)
def test_the_rows_a_part_needs_come_from_the_real_arms(arms, need):
    d = decide_split(688, 688, False, **USUAL, arms=arms)
    assert d.required_n == need
    share = 0.5 if arms is None else min(arms) / sum(arms)
    # the rows it needs, split as the arms are, detect the wanted 0.2
    found = normal_two_group_mde(need * share, need * (1 - share), 0.05, 0.8)
    assert found == pytest.approx(0.2, abs=0.003)


def _units(**counts: int) -> list[dict]:
    return [{"column": name, "n_units": n, "n_rows": 10_000} for name, n in counts.items()]


def test_a_unit_makes_the_split_by_unit_and_the_reason_names_it():
    d = decide_split(10_000, 10_000, True, **ARGS, units=_units(school=200), min_units=30)
    assert (d.method, d.unit_column) == ("by_unit", "school")
    assert "once per unit of school" in d.reason and "not exactly" in d.reason
    plain = decide_split(10_000, 10_000, True, **ARGS)
    assert (plain.method, plain.unit_column) == ("random_rows", None)
    assert "unit" not in plain.reason
    assert (d.kind, d.sizes, d.required_n) == (plain.kind, plain.sizes, plain.required_n)
