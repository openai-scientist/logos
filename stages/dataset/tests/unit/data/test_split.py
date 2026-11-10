import pytest
from logos_contract.handoff import SplitKind

from logos_dataset.data.split import decide_split, detectable_effect, required_n

ARGS = {
    "exploration_fraction": 0.2,
    "reserve_fraction": 0.2,
    "min_rows": 100,
    "effect_size": 0.2,
    "alpha": 0.05,
    "power": 0.8,
}


def test_required_n_small_effect():
    assert required_n(0.2, 0.05, 0.8) == 786


def test_the_effect_two_groups_can_show_agrees_with_the_rows_two_equal_groups_need():
    assert detectable_effect(393, 393, 0.05, 0.8) == pytest.approx(0.2, abs=0.001)
    assert detectable_effect(50, 950, 0.05, 0.8) == pytest.approx(0.4065, abs=0.001)


def test_the_rows_a_split_keeps_are_promised_for_one_comparison_of_equal_groups_only():
    assert "one comparison of two equal groups" in decide_split(5000, 5000, False, **ARGS).reason


def test_too_few_rows_is_no_split():
    d = decide_split(50, 50, True, **ARGS)
    assert d.kind == SplitKind.none and "too few complete rows" in d.reason
    assert d.code == "too_few_rows"


def test_a_count_of_complete_rows_under_min_cell_is_not_printed():
    d = decide_split(1000, 3, False, **ARGS, min_cell=5)
    assert "fewer than 5 of 1000" in d.reason and "3 of" not in d.reason
    assert "50 of 1000" in decide_split(1000, 50, False, **ARGS, min_cell=5).reason


def test_a_count_of_complete_rows_that_leaves_few_rows_out_is_not_printed():
    d = decide_split(100, 97, False, **{**ARGS, "min_rows": 100}, min_cell=5)
    assert "more than 95 of 100" in d.reason and "97" not in d.reason


def test_no_reserve_leaves_the_split_by_unit_to_the_parts_it_has():
    none = {**ARGS, "reserve_fraction": 0.0}
    d = decide_split(10_000, 10_000, False, **none, units=_units(id=10_000), min_units=30)
    assert (d.kind, d.unit_column) == (SplitKind.two_way, "id")
    assert d.code is None


def test_exploring_three_way_then_two_way():
    assert decide_split(10_000, 10_000, True, **ARGS).kind == SplitKind.three_way
    assert decide_split(1_400, 1_400, True, **ARGS).kind == SplitKind.three_way  # 840 >= 786
    small = decide_split(1_200, 1_200, True, **ARGS)  # 720 < 786
    assert small.kind == SplitKind.two_way
    assert set(small.fractions) == {"exploration", "confirmation"}


def test_question_first_split():
    d = decide_split(1_000, 1_000, False, **ARGS)  # 800 >= 786
    assert d.kind == SplitKind.two_way and set(d.fractions) == {"confirmation", "reserve"}
    low = decide_split(900, 900, False, **ARGS)
    assert low.kind == SplitKind.none and low.code == "underpowered"


USUAL = {**ARGS, "exploration_fraction": 0.3, "reserve_fraction": 0.15, "keep_exploration": True}


def test_a_usual_run_has_three_parts_while_the_confirmation_part_keeps_its_power():
    d = decide_split(1_500, 1_500, False, **USUAL)  # 825 >= 786
    assert d.kind == SplitKind.three_way and d.code is None
    assert d.fractions["exploration"] == 0.3 and d.fractions["reserve"] == 0.15
    assert d.sizes["confirmation"] >= d.required_n


def test_a_usual_run_gives_up_the_reserve_before_the_exploration_part():
    d = decide_split(1_200, 1_200, False, **USUAL)  # 660 < 786, without a reserve 840
    assert d.kind == SplitKind.two_way and set(d.fractions) == {"exploration", "confirmation"}
    assert d.code is None and d.sizes["confirmation"] >= d.required_n


def test_a_usual_run_with_too_few_rows_for_exploration_keeps_none_and_says_so():
    d = decide_split(1_000, 1_000, False, **USUAL)  # 700 < 786, without exploration 850
    assert d.kind == SplitKind.two_way and set(d.fractions) == {"confirmation", "reserve"}
    assert d.code == "no_exploration" and "no rows are kept for exploration" in d.reason


def test_a_usual_run_under_the_power_even_alone_is_not_split():
    d = decide_split(900, 900, False, **USUAL)  # 765 < 786
    assert d.kind == SplitKind.none and d.code == "underpowered"


def test_the_setting_off_leaves_a_usual_run_with_no_exploration_part():
    off = {**USUAL, "keep_exploration": False}
    d = decide_split(1_500, 1_500, False, **off)
    assert set(d.fractions) == {"confirmation", "reserve"} and d.code is None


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


def test_no_split_has_no_unit_to_keep_whole():
    d = decide_split(50, 50, True, **ARGS, units=_units(school=200), min_units=30)
    assert d.kind == SplitKind.none and d.unit_column is None and d.method == "random_rows"


def test_four_sites_are_too_few_units_for_any_split_and_the_table_is_not_split():
    d = decide_split(10_000, 10_000, True, **ARGS, units=_units(site=4), min_units=30)
    assert (d.kind, d.code, d.method, d.unit_column) == (
        SplitKind.none,
        "too_few_units",
        "random_rows",
        None,
    )
    assert d.fractions == {"confirmation": 1.0} and "4" in d.reason and "30" in d.reason
    # Violation case: 200 units leave every part more than 30, so the split by unit stays.
    kept = decide_split(10_000, 10_000, True, **ARGS, units=_units(site=200), min_units=30)
    assert (kept.kind, kept.method, kept.unit_column) == (SplitKind.three_way, "by_unit", "site")


def test_a_reserve_that_leaves_a_part_under_the_floor_is_dropped_before_the_split_is():
    args = {**ARGS, "exploration_fraction": 0.3}
    d = decide_split(10_000, 10_000, True, **args, units=_units(site=120), min_units=30)
    assert d.kind == SplitKind.two_way and d.unit_column == "site"  # 0.2 of 120 is 24 units
    assert "under 30 of them" in d.reason
    assert set(d.fractions) == {"exploration", "confirmation"}
    question_first = decide_split(
        10_000, 10_000, False, **args, units=_units(site=120), min_units=30
    )
    assert question_first.kind == SplitKind.none and question_first.code == "too_few_units"


def test_the_coarsest_column_with_enough_units_is_the_one_kept_whole():
    found = _units(site=4, school=60, pupil=900)
    d = decide_split(10_000, 10_000, True, **ARGS, units=found, min_units=30)
    assert d.unit_column == "pupil" and d.kind == SplitKind.three_way  # 0.2 of 60 is 12
    assert (
        decide_split(10_000, 10_000, True, **ARGS, units=found, min_units=5).unit_column == "school"
    )


def _found(**counts: int) -> list[dict]:
    return [{**u, "found": True} for u in _units(**counts)]


def test_columns_found_with_too_few_values_keep_the_split_by_row():
    geography = _found(state=50, region=4, division=9)
    d = decide_split(100_000, 100_000, True, **ARGS, units=geography, min_units=30)
    assert (d.kind, d.method, d.unit_column, d.code) == (
        SplitKind.three_way,
        "random_rows",
        None,
        None,
    )
    assert "state looks like a grouping with only 50 values" in d.reason
    assert "two parts" in d.reason and d.sizes == decide_split(100_000, 100_000, True, **ARGS).sizes


def test_a_found_column_with_enough_values_is_still_the_unit():
    d = decide_split(10_000, 10_000, True, **ARGS, units=_found(subject=500), min_units=30)
    assert (d.kind, d.method, d.unit_column) == (SplitKind.three_way, "by_unit", "subject")


def test_four_sites_found_by_their_values_keep_a_row_split_and_say_so():
    d = decide_split(10_000, 10_000, True, **ARGS, units=_found(site=4), min_units=30)
    assert (d.kind, d.method, d.code) == (SplitKind.three_way, "random_rows", None)
    assert "site looks like a grouping with only 4 values" in d.reason
    named = decide_split(10_000, 10_000, True, **ARGS, units=_units(site_id=4), min_units=30)
    assert (named.kind, named.code) == (SplitKind.none, "too_few_units")
    both = [*_units(site_id=4), *_found(state=50)]
    mixed = decide_split(10_000, 10_000, True, **ARGS, units=both, min_units=30)
    assert (mixed.kind, mixed.code) == (SplitKind.none, "too_few_units")
