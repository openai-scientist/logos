"""``rerun.py`` of a package tells a number run again from a number that changed: the jitter of a
random forest on the same rows and seed (about 1e-6 in a fold) is the same number, a move of the
fourth decimal is a difference."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from logos_execution import page, recount, rerun_package


def _run(scale: float = 1.0, moved: float = 0.0):
    """A frozen result and the scores of a run again: every score times ``scale``, the first fold
    of B moved by ``moved``."""
    rng = random.Random(5)
    folds = {c: [{"repeat": 0, "fold": i, "average_precision": rng.uniform(0.2, 0.4)}
                 for i in range(5)] for c in ("A", "B")}  # fmt: skip
    then = {c: [dict(f) for f in fs] for c, fs in folds.items()}
    now = {c: [{**f, "average_precision": f["average_precision"] * scale} for f in fs]
           for c, fs in folds.items()}  # fmt: skip
    now["B"][0]["average_precision"] += moved
    diffs = [
        b["average_precision"] - a["average_precision"] for a, b in zip(*then.values(), strict=True)
    ]
    draws = [rng.gauss(0.03, 0.01) for _ in range(400)]
    result = {
        "arms": [{"name": c, "config": c, "metric": "average_precision",
                  "value": float(np.mean([f["average_precision"] for f in then[c]]))}
                 for c in then],
        "items": [
            {"key": "B-A", "label": "B - A", "metric": "average_precision", "compared": "B",
             "reference": "A", "evidence": {"method": "corrected_resampled_t", "values": diffs}},
            {"key": "B-A", "label": "B - A (bootstrap)",
             "evidence": {"method": "paired_bootstrap", "estimate": 0.03, "draws": draws}},
            {"key": "B-A", "label": "B - A (interval)",
             "evidence": {"method": "registered_interval", "estimate": 0.03, "se": 0.004,
                          "df": None}},
        ],
    }  # fmt: skip
    width = 0.004 * 2 * rerun_package.Z95
    scores = {
        "configs": now,
        "paired": [{"compared": "B", "reference": "A", "estimate": 0.03 * scale,
                    "draws": [d * scale for d in draws]}],
        "estimate": {"values": [0.03 * scale, 0.03 * scale - width * scale / 2,
                                0.03 * scale + width * scale / 2]},
    }  # fmt: skip
    return result, scores


def test_the_same_run_again_agrees():
    assert rerun_package.differences(*_run()) == []


def test_a_random_forests_jitter_is_the_same_number():
    assert rerun_package.differences(*_run(scale=1 + 1e-6)) == []
    assert rerun_package.differences(*_run(scale=1 - 3e-6)) == []
    # the move the bench saw in run real-3: one fold of a random forest, by 1e-6
    assert rerun_package.differences(*_run(moved=-0.014809380 + 0.014808384)) == []


def test_a_move_of_the_fourth_decimal_is_a_difference():
    found = rerun_package.differences(*_run(moved=1e-4))
    assert any(line.startswith("B: ") and "a score" in line for line in found)
    assert any(line.startswith("B - A (fold 1)") and "a difference" in line for line in found)


def test_every_number_moved_by_a_thousandth_of_its_value_differs():
    found = rerun_package.differences(*_run(scale=1 + 1e-3))
    width = "B - A (interval) (width of the interval)"
    assert {line.split(":")[0] for line in found} >= {
        "A", "B", "B - A (bootstrap)", "B - A (interval)", width}  # fmt: skip


def _rmse(scale: float = 1.0, moved: float = 0.0):
    """Two models scored by RMSE near 10,000 that differ by about 50 a fold."""
    rng = random.Random(7)
    then = {"A": [10_000 + rng.uniform(-200, 200) for _ in range(5)]}
    then["B"] = [a - 50 + rng.uniform(-5, 5) for a in then["A"]]
    # the jitter of one model alone: the difference takes all of it
    now = {"A": [v * scale for v in then["A"]], "B": list(then["B"])}
    now["B"][0] += moved
    configs = {c: [{"repeat": 0, "fold": i, "rmse": v} for i, v in enumerate(vs)]
               for c, vs in now.items()}  # fmt: skip
    result = {
        "arms": [
            {"name": c, "config": c, "metric": "rmse", "value": float(np.mean(vs))}
            for c, vs in then.items()
        ],
        "items": [
            {
                "key": "B-A",
                "label": "B - A",
                "metric": "rmse",
                "compared": "B",
                "reference": "A",
                "evidence": {
                    "method": "corrected_resampled_t",
                    "values": [b - a for a, b in zip(then["A"], then["B"], strict=True)],
                },
            }
        ],
    }
    return result, {"configs": configs}  # fmt: skip


def test_a_difference_of_large_scores_moves_with_the_scores_it_subtracts():
    """RMSEs near 10,000 jitter by about 0.01: their difference of 50 moves as much."""
    assert rerun_package.differences(*_rmse(scale=1 + 1e-6)) == []
    found = rerun_package.differences(*_rmse(moved=1.0))
    assert any(line.startswith("B - A (fold 1)") for line in found), found


@pytest.mark.parametrize("script", [rerun_package, recount])
def test_the_table_in_the_package_is_read_and_one_made_before_asks_for_it(tmp_path, script, capfd):
    shutil.copy(script.__file__, tmp_path / "script.py")
    pd.DataFrame({"y": [1, 0]}).to_parquet(tmp_path / "clean.parquet")

    def run(splits, *args):
        (tmp_path / "splits.json").write_text(json.dumps(splits), "utf-8")
        return subprocess.run([sys.executable, "script.py", *args], cwd=tmp_path).returncode

    before = {"rows": 2, "sealed": "AA==", "runs": {}}
    assert run(before) == 2  # it says how to name the table
    assert run(before, "clean.parquet") == 0
    enclosed = {**before, "table": "clean.parquet", "blank": {"y": "int64"}}
    assert run(enclosed) == 0
    shutil.copy(tmp_path / "clean.parquet", tmp_path / "other.parquet")
    capfd.readouterr()
    told = [run(enclosed, x) == 0 and "not the table" in capfd.readouterr().out
            for x in ("./clean.parquet", "other.parquet")]  # fmt: skip
    assert told == [False, script is rerun_package]


def test_the_first_page_says_whose_data_the_package_holds():
    table = {"file": "data/clean.parquet", "rows": 2000, "columns": 3, "personal": ["email"],
             "unread": ["age", "y"],
             "blank": {"columns": ["y"], "rows": 400, "timing_open": ["age"]}}  # fmt: skip
    said = " ".join(page._enclosed(table))
    assert "every row" in said and "personal data: `email`" in said
    assert "Nobody has said whether these hold personal data: `age`, `y`" in said
    assert "400 rows" in said and "left blank: `y`." in said
    assert "Columns whose timing is still open are not blanked: `age`." in said
    nobody = page._enclosed({**table, "personal": [], "unread": ["email", "age", "y"]})
    assert "Nobody has read the column names" in " ".join(nobody)
    assert "not in this package: gone" in page._enclosed({"file": None, "why": "gone"})[0]
