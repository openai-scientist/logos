import pandas as pd

from logos_dataset.data.quality import (
    disclosure_violations,
    missingness_patterns,
    profile_quality,
    suppress_counts,
)


def test_profile_quality_dimensions():
    frame = pd.DataFrame({"a": [1, 1, 2, None, 3, 3], "b": list("xyzxyz")})
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    report = profile_quality(frame, 3)
    assert report["duplicate_rows"] == 1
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
