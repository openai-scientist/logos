"""The wrapped detectors on a table with planted truths: ten rows far from the rest, a change of
level halfway down a column, and fifteen straight-line and fifteen random respondents to a block
of ten questions."""

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset import detectors
from logos_dataset.study import check

pytestmark = pytest.mark.as_in_production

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


def test_the_minimum_covariance_determinant_run_side_by_side_is_sklearns():
    import warnings

    from sklearn.covariance import MinCovDet

    from logos_dataset import detectors

    rng = np.random.default_rng(8)
    x = rng.normal(size=(3200, 12)) @ rng.normal(size=(12, 12))
    x[:40] += 9  # rows far from the rest
    for seed in (0, 7):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = MinCovDet(random_state=seed).fit(x)
        fast, used = detectors._min_cov_det(x, seed)
        assert used == 3200 // 300  # each subset was read side by side
        assert np.array_equal(fast.support_, plain.support_)
        assert np.allclose(fast.location_, plain.location_, rtol=1e-10, atol=1e-12)
        assert np.allclose(fast.covariance_, plain.covariance_, rtol=1e-10, atol=1e-12)
        assert np.array_equal(fast.mahalanobis(x) > 30, plain.mahalanobis(x) > 30)
    # a table of 500 rows or fewer has no subsets: sklearn reads it as it is
    small, used = detectors._min_cov_det(x[:400], 0)
    assert used == 0 and small.support_.sum() > 200


def test_fits_that_overlap_leave_the_blas_threads_as_they_found_them():
    import threading

    from threadpoolctl import threadpool_info

    def blas():
        return [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]

    before = blas()
    first, second = detectors._one_blas_thread(), detectors._one_blas_thread()
    first.__enter__()
    second.__enter__()
    assert set(blas()) == {1}
    first.__exit__(None, None, None)  # the first to start ends first: the other still runs
    assert set(blas()) == {1}
    second.__exit__(None, None, None)
    assert blas() == before
    # and fits run at once on threads end with them as they were
    x = np.random.default_rng(2).normal(size=(1200, 4))
    runs = [threading.Thread(target=detectors._min_cov_det, args=(x, s)) for s in range(3)]
    for r in runs:
        r.start()
    for r in runs:
        r.join()
    assert blas() == before


def test_on_many_rows_the_usual_shape_is_learnt_on_a_sample_and_every_row_is_judged():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(9000, 3))
    x[:40] += 12
    frame = pd.DataFrame(x, columns=["x1", "x2", "x3"])
    found = detectors.mcd_outliers(frame, list(frame), seed=1)
    assert found.used_rows == 9000 and found.statistics["fit_rows"] == 5000
    assert set(range(40)) <= set(found.positions.tolist())  # in the sample or not
    assert len(found.positions) < 40 + 9000 * 0.005
    small = detectors.mcd_outliers(frame[:5000], list(frame), seed=1)
    assert "fit_rows" not in small.statistics
