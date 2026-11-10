import numpy as np
import pandas as pd

from logos_tables.quality import (
    disclosure_violations,
    missingness_patterns,
    profile_quality,
    repeated_rows_above_chance,
    suppress_counts,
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


def test_structured_missingness():
    employment = ["Employed"] * 40 + ["Not employed"] * 40 + ["Other"] * 3
    remote = ["Remote"] * 36 + [None] * 4 + [None] * 36 + ["Remote"] * 4 + ["x"] * 3
    frame = pd.DataFrame({"Employment": employment, "RemoteWork": remote})
    found = missingness_patterns(frame, high=0.8, low=0.2, min_cell=5, max_levels=10)
    assert found == [
        {
            "column": "RemoteWork",
            "by": "Employment",
            "kind": "structured_missingness",
            "levels": {"Employed": 0.1, "Not employed": 0.9},
        }
    ]


def test_missingness_ignores_uniform_missing():
    frame = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 20, "v": [None, 1.0] * 20})
    assert missingness_patterns(frame, 0.8, 0.2, 5, 10) == []


def test_suppress_counts_keeps_zero():
    assert suppress_counts({"a": 0, "b": 2, "c": 5}, 5) == {"a": 0, "b": None, "c": 5}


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


def test_a_table_of_only_identifiers_has_no_repeated_rows():
    assert repeated_rows_above_chance(pd.DataFrame({"id": range(10)})) == 0
    assert repeated_rows_above_chance(pd.DataFrame({"id": []})) == 0
