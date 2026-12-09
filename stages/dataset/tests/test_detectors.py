"""The wrapped detectors on a table with planted truths: ten rows far from the rest, a change of
level halfway down a column, and fifteen straight-line and fifteen random respondents to a block
of ten questions."""

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset import detectors
from logos_dataset.study import check

N = 600
OUTLIERS = np.arange(5, 600, 60)  # 10 rows
STRAIGHT = np.arange(3, 600, 40)  # 15 rows answering 3 everywhere
RANDOM = np.arange(23, 600, 40)  # 15 rows answering at random


def _planted(seed=11):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=N)
    frame = pd.DataFrame(
        {
            "x1": (z + 0.5 * rng.normal(size=N)).round(4),
            "x2": (2 * z + rng.normal(size=N)).round(4),
            "x3": (10 + 3 * rng.normal(size=N)).round(4),
        }
    )
    frame.loc[OUTLIERS, ["x1", "x2", "x3"]] += [6.0, -12.0, 18.0]
    level = rng.normal(0, 1, N)
    level[N // 2 :] += 1.5
    frame["level"] = level.round(4)
    trait = rng.normal(size=N)
    for i in range(10):
        answer = np.clip(np.round(3 + 1.1 * trait + 0.7 * rng.normal(size=N)), 1, 5)
        if i % 2:  # half the questions are worded the other way round
            answer = 6 - answer
        frame[f"q{i}"] = answer.astype(int)
    items = [f"q{i}" for i in range(10)]
    frame.loc[STRAIGHT, items] = 3
    frame.loc[RANDOM, items] = rng.integers(1, 6, size=(len(RANDOM), 10))
    return frame


def test_mcd_and_the_isolation_forest_find_the_planted_rows():
    frame = _planted()
    columns = ["x1", "x2", "x3"]
    for found in (
        detectors.mcd_outliers(frame, columns, seed=1),
        detectors.isolation_outliers(frame, columns, seed=1),
    ):
        flagged = set(found.positions.tolist())
        assert set(OUTLIERS.tolist()) <= flagged
        assert len(flagged) <= 2 * len(OUTLIERS)


def test_pelt_finds_the_change_of_level_and_nothing_in_noise():
    frame = _planted()
    (at,) = detectors.change_points(frame["level"])
    assert abs(at - N // 2) <= N // 50
    assert detectors.change_points(pd.Series(np.random.default_rng(2).normal(size=N))) == []


def test_longstring_and_irv_find_straight_lines_and_the_distance_finds_random_answers():
    frame = _planted()
    items = detectors.item_block(frame, list(frame.columns))
    assert items == [f"q{i}" for i in range(10)]
    found = detectors.careless(frame, items)
    for index in ("longstring", "irv"):
        flagged = set(found[index].positions.tolist())
        assert set(STRAIGHT.tolist()) <= flagged
        assert len(flagged - set(STRAIGHT.tolist())) <= 3
    random = set(found["mahalanobis"].positions.tolist())
    # most of them: a random pattern can fall near the others' by chance
    assert len(random & set(RANDOM.tolist())) >= 10
    assert len(random - set(RANDOM.tolist())) <= 3


def test_the_suite_turns_each_detector_into_a_finding_with_counts(tmp_path):
    path = tmp_path / "planted.csv"
    _planted().to_csv(path, index=False)
    checked = check(path, MemoryRecord())
    by = {(f.check, f.kind): f for f in checked.findings}
    mcd = by[("mcd", "multivariate_outlier")]
    assert len(OUTLIERS) <= mcd.counts["n_flagged"] <= 2 * len(OUTLIERS)
    assert by[("isolation_forest", "multivariate_outlier")].counts["n_flagged"] >= len(OUTLIERS)
    breaks = [f for f in checked.findings if f.kind == "change_point"]
    assert [f.columns for f in breaks] == [["level"]]
    assert breaks[0].statistics["at_share_of_rows"] == [pytest.approx(0.5, abs=0.02)]
    assert by[("careless", "careless_longstring")].counts["n_flagged"] >= len(STRAIGHT)
    assert by[("careless", "careless_irv")].counts["n_flagged"] >= len(STRAIGHT)
    assert by[("careless", "careless_mahalanobis")].counts["n_flagged"] >= 10
    # counts, never rows
    assert all("positions" not in f.statistics for f in checked.findings)


def test_a_table_without_a_block_of_questions_has_careless_not_applicable(tmp_path):
    path = tmp_path / "plain.csv"
    _planted()[["x1", "x2", "x3"]].to_csv(path, index=False)
    checked = check(path, MemoryRecord())
    (careless,) = [f for f in checked.findings if f.check == "careless"]
    assert careless.kind == "skipped" and careless.statistics["reason"] == "no_item_block"
