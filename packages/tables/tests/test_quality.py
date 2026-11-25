import pytest

from logos_tables.quality import (
    disclosure_violations,
    names_small,
    suppress_together,
)


def test_one_side_of_a_check_is_withheld_with_the_other_so_subtraction_gives_nothing():
    run = {"rows_checked": 900, "failing": 10, "below": 3, "above": 7}
    assert suppress_together(run, 5) == {
        "rows_checked": 900,
        "failing": 10,
        "below": None,
        "above": None,
    }
    wide = {"rows_checked": 900, "failing": 20, "below": 8, "above": 12}
    assert suppress_together(wide, 5) == wide  # positive control


def test_a_part_that_leaves_a_small_rest_of_its_whole_is_withheld():
    assert suppress_together({"rows_checked": 500, "failing": 498}, 5)["failing"] is None
    assert suppress_together({"n_rows": 500, "n_zero": 497}, 5)["n_zero"] is None
    assert suppress_together({"n_rows": 500, "n_zero": 495}, 5)["n_zero"] == 495  # positive control


def test_a_small_failing_count_takes_both_sides_with_it():
    shown = suppress_together({"rows_checked": 900, "failing": 3, "below": 3, "above": 0}, 5)
    assert (shown["failing"], shown["below"], shown["above"]) == (None, None, None)


def test_names_small_reads_the_part_and_what_is_left_of_the_whole():
    assert names_small(3, 1000, 5) and names_small(997, 1000, 5)
    assert not names_small(0, 1000, 5) and not names_small(1000, 1000, 5)
    assert not names_small(500, 1000, 5)  # positive control


def _null(tally):
    bins = [{"bin_low": i, "bin_high": i + 1, tally: i + 1} for i in range(4)]
    return {"observed": 1.0, "bins": bins}


def _figure(unit):
    return {
        "y": {"field": "count", "label": "Permutations", "unit": unit},
        "rows": [{"bin_low": 0.0, "count": 2}, {"role": "observed", "p_value": 0.1}],
    }


@pytest.mark.parametrize(
    ("obj", "found"),
    [
        ({"unit": "permutations", "count": 3}, True),  # a label inside the artifact exempts nothing
        ({"null": {**_null("count"), "unit": "permutations"}}, True),
        (_figure("permutations"), True),
        (_figure(None), True),
        ({"null": _null("permutations")}, False),  # positive control: its own key is no cell
    ],
)
def test_a_small_count_is_flagged_whatever_the_artifact_says_it_counts(obj, found):
    assert bool(disclosure_violations(obj, 5)) is found
