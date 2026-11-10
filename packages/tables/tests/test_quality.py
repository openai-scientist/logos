import numpy as np
import pandas as pd

from logos_tables.quality import (
    disclosure_violations,
    names_small,
    profile_quality,
    repeated_rows_above_chance,
    suppress_counts,
    suppress_together,
)


def test_profile_quality_dimensions():
    frame = pd.DataFrame({"a": [1, 1, 2, None, 3, 3], "b": list("xyzxyz")})
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    report = profile_quality(frame, 3)
    assert report["rows"] == 7
    column = report["columns"]["a"]
    assert column["completeness"]["value"] == round(6 / 7, 4)
    assert column["validity"] == {"value": None, "reason": "no check yet"}
    assert column["consistency"]["reason"] == "no check yet"
    assert report["timeliness"]["reason"] == "not measured from the rows"


def test_timeliness_from_date_column():
    frame = pd.DataFrame({"d": pd.to_datetime(["2020-05-01", "2023-01-01"])})
    assert profile_quality(frame, 1)["timeliness"] == {"min_year": 2020, "max_year": 2023}


def test_suppress_counts_keeps_zero():
    assert suppress_counts({"a": 0, "b": 2, "c": 5}, 5) == {"a": 0, "b": None, "c": 5}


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


def test_disclosure_violations_paths():
    obj = {"levels": [{"count": 3}, {"count": 9}], "n": 4, "deep": {"x": {"n": 0}, "count": 1}}
    assert disclosure_violations(obj, 5) == ["levels[0].count", "n", "deep.count"]
    assert disclosure_violations({"count": 5, "n": 0}, 5) == []


def _survey(n: int = 3000, seed: int = 1) -> pd.DataFrame:
    """No id column: a binary exposure, a binary outcome that depends on it, three 1-to-5 items."""
    rng = np.random.default_rng(seed)
    x = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.10 + 0.30 * x)
    items = {f"item{k}": rng.integers(1, 6, n) for k in range(3)}
    return pd.DataFrame({"x": x, "y": y, **items})


def test_respondents_who_share_an_answer_pattern_are_not_duplicates():
    """3000 respondents over 2*2*125 = 500 cells repeat 2500 rows by chance. The old count
    returned 2539 and the stage dropped them; no repeat is above the shuffled baseline."""
    frame = _survey()
    assert int(frame.duplicated().sum()) > 2400  # positive control: the raw count is large
    assert profile_quality(frame, 5)["duplicate_rows"] <= 0.01 * len(frame)


def test_a_copy_under_a_fresh_row_number_is_counted():
    """Wide continuous columns never repeat by chance. 60 of 3000 rows are entered twice with a
    new id: the id makes them differ for ``DataFrame.duplicated``, not for the count."""
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(3000, 8)), columns=list("abcdefgh"))
    frame.insert(0, "row", range(3000))
    copies = frame.iloc[:60].copy()
    copies["row"] = range(3000, 3060)
    table = pd.concat([frame, copies], ignore_index=True)
    assert int(table.duplicated().sum()) == 0  # positive control: the key hides them
    assert profile_quality(table, 5)["duplicate_rows"] == 60
    assert profile_quality(table, 5, identifiers=["row"])["duplicate_rows"] == 60
    assert profile_quality(frame, 5)["duplicate_rows"] == 0


def _with_near_empty_rows() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(rng.normal(size=(3000, 8)), columns=list("abcdefgh"))
    near_empty = pd.DataFrame(np.nan, index=range(200), columns=list("abcdefgh"))
    near_empty["a"] = 1.0
    return pd.concat([frame, near_empty], ignore_index=True)


def test_rows_that_repeat_with_almost_nothing_filled_are_not_copies():
    assert profile_quality(_with_near_empty_rows(), 5)["duplicate_rows"] == 0


def test_a_lower_share_reads_the_near_empty_rows_again():
    # positive control: those rows are repeats, and the share is what leaves them out
    table = _with_near_empty_rows()
    assert int(table.duplicated().sum()) == 199
    assert profile_quality(table, 5, min_filled_share=0.1)["duplicate_rows"] > 150


def test_a_table_of_only_identifiers_has_no_repeated_rows():
    assert repeated_rows_above_chance(pd.DataFrame({"id": range(10)})) == 0
    assert repeated_rows_above_chance(pd.DataFrame({"id": []})) == 0
