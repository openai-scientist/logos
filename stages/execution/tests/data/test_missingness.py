import json

import numpy as np
import pandas as pd
import pytest

from logos_execution.data.dryrun import dry_run
from logos_execution.data.missingness import FLAG, missingness_by_arm
from tests.data.builders import card, program, survey, survey_card, variable

PLANTED = 7777.7777


def _frame(share_a: float, share_b: float, n: int = 2000) -> pd.DataFrame:
    """Outcome missing in ``share_a`` of the rows of arm a and ``share_b`` of arm b."""
    frame = survey(n=n, effect=0.5)
    for arm, share in (("a", share_a), ("b", share_b)):
        rows = frame.index[frame["group"] == arm]
        frame.loc[rows[: int(len(rows) * share)], "y"] = np.nan
    return frame


def _fact(frame: pd.DataFrame, **changes) -> dict:
    report = dry_run(
        program(**changes), survey_card(), frame, np.ones(len(frame), dtype=bool), 1, 5, 800
    )
    return report["missingness"]


def _arm(fact: dict, name: str) -> dict:
    return next(a for a in fact["arms"] if a["arm"] == name)


def test_a_gap_in_the_missing_shares_gives_the_flag_with_the_shares():
    frame = _frame(0.05, 0.40)
    fact = _fact(frame)
    for name in ("a", "b"):
        rows = frame[frame["group"] == name]
        assert _arm(fact, name)["rows"] == len(rows)
        assert _arm(fact, name)["outcome_share"] == pytest.approx(rows["y"].isna().mean(), abs=1e-4)
    assert _arm(fact, "a")["outcome_share"] == pytest.approx(0.05, abs=0.01)
    assert _arm(fact, "b")["outcome_share"] == pytest.approx(0.40, abs=0.01)
    assert fact["flag"] == FLAG
    assert fact["exposure_missing"] == "<5"


def test_the_sentence_names_the_arm_and_the_shares():
    sentence = _fact(_frame(0.05, 0.40))["sentence"]
    assert "'b'" in sentence
    assert "'a'" in sentence
    assert "40% against 5%" in sentence
    assert "cannot tell why" in sentence


def test_equal_missing_shares_give_no_flag():
    fact = _fact(_frame(0.2, 0.2))
    assert fact["flag"] is None
    assert fact["sentence"] is None


def test_the_flag_follows_the_setting():
    frame = _frame(0.10, 0.15)
    assert _fact(frame)["flag"] is None
    report = dry_run(
        program(), survey_card(), frame, np.ones(len(frame), dtype=bool), 1, 5, 800, 0.04
    )
    assert report["missingness"]["flag"] == FLAG


def test_a_missing_covariate_counts_in_any_missing_but_not_in_the_outcome():
    frame = survey(n=2000)
    frame.loc[frame.index[frame["group"] == "b"][:300], "age"] = np.nan
    fact = _fact(frame, covariates=["age"])
    assert _arm(fact, "a")["any_missing"] == "<5"
    assert _arm(fact, "b")["outcome_missing"] == "<5"
    assert fact["flag"] == FLAG
    assert "covariate" in fact["sentence"]


def test_rows_with_a_missing_exposure_are_counted_apart():
    frame = _frame(0.1, 0.1)
    frame.loc[frame.index[:50], "group"] = np.nan
    fact = _fact(frame)
    assert fact["exposure_missing"] == 50
    assert sum(a["rows"] for a in fact["arms"]) == len(frame) - 50


def test_a_numeric_exposure_is_split_at_its_median():
    rng = np.random.default_rng(3)
    dose = rng.normal(0, 1, 1000)
    y = pd.Series(rng.normal(0, 1, 1000))
    y[dose > np.median(dose)] = y[dose > np.median(dose)].mask(rng.random(500) < 0.4)
    prepared = pd.DataFrame({"dose": dose, "y": y})
    fact = missingness_by_arm(prepared, program(exposure=["dose"]), None, 5, 0.1, "H1-main")
    assert fact["arms_by"] == "median"
    low, high = fact["arms"]
    assert low["arm"].startswith("at or below the median")
    assert high["arm"].startswith("above the median")
    assert low["rows"] == 500
    assert high["rows"] == 500
    assert low["outcome_share"] == 0.0 or low["outcome_share"] is None
    assert high["outcome_share"] == pytest.approx(0.4, abs=0.06)
    assert fact["flag"] == FLAG
    assert "split at its median" in fact["sentence"]


def test_a_numeric_exposure_runs_through_the_dry_run():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"dose": rng.normal(0, 1, 600), "y": rng.normal(0, 1, 600)})
    frame.loc[frame["dose"] > 0, "y"] = frame.loc[frame["dose"] > 0, "y"].mask(
        rng.random((frame["dose"] > 0).sum()) < 0.5
    )
    this = card(variable("dose", 0, "scale"), variable("y", 1, "scale"))
    report = dry_run(
        program(exposure=["dose"], reference_level=None),
        this,
        frame,
        np.ones(600, dtype=bool),
        1,
        5,
        500,
    )
    assert report["missingness"]["arms_by"] == "median"
    assert report["missingness"]["flag"] == FLAG


def test_a_small_cell_is_hidden_and_a_large_gap_still_flags():
    frame = survey(n=400, effect=0.5)
    rows = frame.index[frame["group"] == "b"]
    frame.loc[rows[:4], "y"] = np.nan
    fact = _fact(frame)
    assert _arm(fact, "b")["outcome_missing"] == "<5"
    assert _arm(fact, "b")["outcome_share"] is None
    assert fact["flag"] is None
    frame.loc[rows[: len(rows) // 2], "y"] = np.nan
    assert _fact(frame)["flag"] == FLAG


def test_the_fact_holds_no_outcome_value_and_the_matcher_finds_one_in_the_table():
    frame = _frame(0.05, 0.40)
    frame.loc[frame.index[frame["group"] == "a"][-1], "y"] = PLANTED
    needle = str(PLANTED)
    assert needle in frame.to_json()  # the matcher finds the value where it is
    text = json.dumps(_fact(frame))
    assert needle not in text
    assert "7777" not in text
    assert needle in text + needle  # the same matcher finds it when it is present
