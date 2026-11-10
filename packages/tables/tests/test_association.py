import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.association import association_scan
from logos_tables.ops import OPS, exposure_scan

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "association_reference.json").read_text(encoding="utf-8")
)


def reference_table() -> pd.DataFrame:
    # JSON turns the missing cells into null; a column of strings stays text
    return pd.DataFrame(REFERENCE["table"])


def scan(frame, *, cluster=None, **changes):
    args = {
        "outcomes": list(REFERENCE["adjust"]),
        "exposures": REFERENCE["exposures"],
        "adjust": REFERENCE["adjust"],
        "cluster": cluster,
        "min_rows": 30,
        "min_cell": 5,
        **changes,
    }
    return association_scan(frame, **args)


@pytest.mark.parametrize("case", ["independent", "clustered"])
def test_each_test_matches_statsmodels_ols(case):
    frame = reference_table()
    tests, skipped = scan(frame, cluster="unit" if case == "clustered" else None)
    expected = {(t["exposure"], t["outcome"]): t for t in REFERENCE["cases"][case]}
    assert skipped == 0 and len(tests) == len(expected)
    for test in tests:
        want = expected[(test.exposure, test.outcome)]
        assert test.n == want["n"]
        assert test.estimate == pytest.approx(want["estimate"], rel=1e-8)
        assert test.se == pytest.approx(want["se"], rel=1e-8)
        assert test.p_value == pytest.approx(want["p_value"], rel=1e-6, abs=1e-12)


def test_the_effect_is_in_standard_deviations_of_the_outcome_and_of_a_numeric_exposure():
    frame = reference_table()
    tests, _ = scan(frame)
    by_pair = {(t.exposure, t.outcome): t for t in tests}
    complete = frame[["age", "pay", "site"]].dropna()
    test = by_pair[("age", "pay")]
    assert test.effect == pytest.approx(
        abs(test.estimate) * complete["age"].std() / complete["pay"].std(), rel=1e-9
    )
    arms = by_pair[("flag", "pay")]
    pay = frame.loc[frame[["age", "site", "pay"]].notna().all(axis=1), "pay"]
    assert arms.effect == pytest.approx(abs(arms.estimate) / pay.std(), rel=1e-9)


def test_a_pair_that_cannot_be_fitted_is_skipped_and_counted():
    frame = reference_table().assign(
        const=1.0, word=["a", "b"] * (len(reference_table()) // 2), few=0.0
    )
    frame.iloc[:4, frame.columns.get_loc("few")] = 1.0
    tests, skipped = scan(frame, exposures=["const", "word", "few", "absent", "age"])
    assert [t.exposure for t in tests if t.outcome == "pay"] == ["age"]
    # const does not vary, word is text, few has an arm under min_cell, absent is not a column
    assert skipped == 8 and len(tests) == 2


def test_too_few_complete_rows_skip_the_test():
    frame = reference_table().iloc[:20]
    tests, skipped = scan(frame)
    assert tests == [] and skipped == 6


def test_the_exposure_is_dropped_from_its_own_adjustment():
    frame = reference_table()
    tests, _ = scan(frame, outcomes=["pay"], adjust={"pay": ["age", "site"]})
    with_age = {t.exposure: t for t in tests}["age"]
    without = scan(frame, outcomes=["pay"], exposures=["age"], adjust={"pay": ["site"]})[0][0]
    assert with_age.estimate == without.estimate and with_age.n == without.n


def test_the_op_answers_names_and_numbers_only_with_a_signed_estimate():
    frame = reference_table()
    args = {
        "outcomes": ["pay"],
        "exposures": ["age", "flag"],
        "adjust": {"pay": ["site"]},
        "min_rows": 30,
        "min_cell": 5,
    }
    found = exposure_scan(frame, args)["exposure_scan"]
    assert found["skipped"] == 0 and len(found["tests"]) == 2
    for test in found["tests"]:
        assert set(test) == {"exposure", "outcome", "estimate", "se", "p_value", "n", "effect"}
        assert set(test["estimate"]) == {"abs", "negative"}
        assert test["estimate"]["abs"] >= 0 and 0 <= test["p_value"] <= 1
    assert "exposure_scan" not in OPS  # the contract lists the operations a runner may run


def test_a_planted_binary_exposure_is_found_and_noise_is_not():
    rng = np.random.default_rng(3)
    rows = 2000
    flag = rng.binomial(1, 0.5, rows).astype(float)
    frame = pd.DataFrame(
        {
            "flag": flag,
            "noise": rng.normal(size=rows),
            "y": 0.5 * flag + rng.normal(size=rows),
        }
    )
    tests, _ = association_scan(
        frame,
        outcomes=["y"],
        exposures=["flag", "noise"],
        adjust={},
        cluster=None,
        min_rows=30,
        min_cell=5,
    )
    by_name = {t.exposure: t for t in tests}
    assert by_name["flag"].p_value < 1e-10 and by_name["flag"].estimate == pytest.approx(
        0.5, abs=0.1
    )
    assert by_name["noise"].p_value > 0.01
