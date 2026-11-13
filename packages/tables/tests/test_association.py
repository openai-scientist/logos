import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall
from pydantic import ValidationError

from logos_tables.association import association_scan
from logos_tables.dominance import EXPLORATION_ONLY
from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS, exposure_scan
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.split import PART_NAMES, split_labels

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
    rows = len(reference_table())
    frame = reference_table().assign(const=1.0, word=[f"w{i}" for i in range(rows)], few=0.0)
    frame.iloc[:4, frame.columns.get_loc("few")] = 1.0
    tests, skipped = scan(frame, exposures=["const", "word", "few", "absent", "age"])
    assert [t.exposure for t in tests if t.outcome == "pay"] == ["age"]
    # const does not vary, word has more levels than max_levels, few has an arm under min_cell,
    # absent is not a column
    assert skipped == 8 and len(tests) == 2


@pytest.mark.parametrize("case", ["independent", "clustered"])
def test_an_exposure_of_labels_matches_the_f_test_of_statsmodels(case):
    frame = reference_table()
    tests, skipped = scan(
        frame, exposures=["team"], cluster="unit" if case == "clustered" else None
    )
    expected = {t["outcome"]: t for t in REFERENCE["levels"][case]}
    assert skipped == 0 and len(tests) == len(expected)
    for test in tests:
        want = expected[test.outcome]
        assert (test.n, test.levels) == (want["n"], want["levels"])
        assert test.estimate is None and test.se is None
        assert test.statistic == pytest.approx(want["statistic"], rel=1e-8)
        assert test.p_value == pytest.approx(want["p_value"], rel=1e-6, abs=1e-12)


def test_an_exposure_of_labels_with_a_level_under_min_cell_or_too_many_levels_is_skipped():
    frame = reference_table()
    # positive control: the three levels each hold enough rows
    assert len(scan(frame, exposures=["team"])[0]) == 2
    rare = frame.copy()
    rare.iloc[:3, rare.columns.get_loc("team")] = "rare"
    assert scan(rare, exposures=["team"]) == ([], 2)
    assert scan(frame, exposures=["team"], max_levels=2) == ([], 2)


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


FRACTIONS = {"exploration": 0.3, "confirmation": 0.55, "reserve": 0.15}
SEED = "ab" * 32


def _effect_only_in(part: str) -> tuple[pd.DataFrame, np.ndarray]:
    """A table where ``y`` follows ``x`` in the rows of one part of the split, and only there."""
    rng = np.random.default_rng(7)
    rows = 3000
    labels = split_labels(rows, SEED, FRACTIONS, None, None, [])
    code = next(c for c, name in PART_NAMES.items() if name == part)
    x = rng.normal(size=rows)
    frame = pd.DataFrame({"x": x, "y": rng.normal(size=rows) + 5.0 * x * (labels == code)})
    return frame, labels


def _job_args(*parts: str) -> dict:
    return {
        "outcomes": ["y"],
        "exposures": ["x"],
        "min_rows": 30,
        "min_cell": 5,
        "rows": {"seed_sha256": SEED, "fractions": FRACTIONS, "parts": list(parts)},
    }


def test_the_table_job_reads_the_exploration_rows_and_no_others():
    frame, labels = _effect_only_in("confirmation")
    found = OPS["exposure_scan"](frame, _job_args("exploration"))["exposure_scan"]
    exploring = next(c for c, name in PART_NAMES.items() if name == "exploration")
    assert found["n_rows"] == (labels == exploring).sum()
    (test,) = found["tests"]
    assert test["n"] == found["n_rows"]
    assert test["effect"] < 0.2 and test["p_value"] > 0.01
    # the same matcher sees the effect when the rows hold it
    planted, _ = _effect_only_in("exploration")
    (seen,) = OPS["exposure_scan"](planted, _job_args("exploration"))["exposure_scan"]["tests"]
    assert seen["effect"] > 0.9 and seen["p_value"] < 1e-6


@pytest.mark.parametrize(
    "parts", [("confirmation",), ("reserve",), ("exploration", "confirmation")]
)
def test_the_table_job_answers_a_fixed_reason_for_any_other_rows(parts):
    frame, _ = _effect_only_in("confirmation")
    answer = OPS["exposure_scan"](frame, _job_args(*parts))
    assert answer == {"exposure_scan": {"reason": EXPLORATION_ONLY}}


def test_the_table_job_refuses_a_call_without_rows():
    frame, _ = _effect_only_in("confirmation")
    args = _job_args("exploration")
    del args["rows"]
    with pytest.raises(ValidationError):
        OPS["exposure_scan"](frame, args)


def test_the_table_job_reads_the_text_cells_of_a_file_as_numbers():
    frame, _ = _effect_only_in("exploration")
    frame["site"] = np.where(frame.index % 2 == 0, "north", "south")
    frame["level"] = (frame.index % 3).astype(float)
    text = frame.astype(str).astype(object)
    text.loc[text.index[0], "y"] = "not a number"
    args = {**_job_args("exploration"), "adjust": {"y": ["site", "level"]}}
    (from_text,) = OPS["exposure_scan"](text, args)["exposure_scan"]["tests"]
    (from_numbers,) = OPS["exposure_scan"](frame, args)["exposure_scan"]["tests"]
    assert from_text["n"] <= from_numbers["n"]
    assert from_text["effect"] == pytest.approx(from_numbers["effect"], abs=0.01)


def test_the_table_job_names_no_column_the_table_lacks():
    frame, _ = _effect_only_in("exploration")
    args = {**_job_args("exploration"), "exposures": ["absent"]}
    assert OPS["exposure_scan"](frame, args) == {"error": UNKNOWN_COLUMN}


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


def _setting_in(part: str) -> pd.DataFrame:
    """A table of text cells where ``y`` differs across three work settings in one part only."""
    rng = np.random.default_rng(11)
    rows = 3000
    labels = split_labels(rows, SEED, FRACTIONS, None, None, [])
    code = next(c for c, name in PART_NAMES.items() if name == part)
    setting = rng.choice(["Remote", "Hybrid", "In-person"], rows)
    y = rng.normal(size=rows) + 1.5 * (setting == "Remote") * (labels == code)
    return pd.DataFrame({"setting": setting, "y": y}).astype(str).astype(object)


def test_the_table_job_tests_an_exposure_of_labels_and_the_answer_passes_the_firewall():
    args = {**_job_args("exploration"), "exposures": ["setting"]}
    ask = TableAsk(filename="t.csv", calls=[TableCall(op="exposure_scan", args=args)])
    (found,) = answer_screened(_setting_in("exploration"), ask)
    (test,) = found["exposure_scan"]["tests"]
    assert test["levels"] == 3 and test["estimate"] is None and test["p_value"] < 1e-6
    # the same scan finds nothing when the difference sits in rows it may not read
    (hidden,) = answer_screened(_setting_in("confirmation"), ask)
    assert hidden["exposure_scan"]["tests"][0]["p_value"] > 0.01
