"""``rerun.py`` of a package tells a number run again from a number that changed: the jitter of a
random forest on the same rows and seed (about 1e-6 in a fold) is the same number, a move of the
fourth decimal is a difference."""

from __future__ import annotations

import hashlib
import json
import random
import runpy
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from logos_execution import recount, rerun_package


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


def test_a_random_forests_jitter_is_the_same_number():
    assert rerun_package.differences(*_run(scale=1 + 1e-6)) == []
    assert rerun_package.differences(*_run(scale=1 - 3e-6)) == []
    # the move the bench saw in run real-3: one fold of a random forest, by 1e-6
    assert rerun_package.differences(*_run(moved=-0.014809380 + 0.014808384)) == []


def test_every_number_moved_by_a_thousandth_of_its_value_differs():
    found = rerun_package.differences(*_run(scale=1 + 1e-3))
    width = "B - A (interval) (width of the interval)"
    assert {line.split(":")[0] for line in found} >= {
        "A", "B", "B - A (bootstrap)", "B - A (interval)", width}  # fmt: skip


@pytest.mark.parametrize("script", [rerun_package, recount])
def test_the_table_in_the_package_is_read_and_one_made_before_asks_for_it(
    tmp_path, script, capsys, monkeypatch
):
    """The script runs as its reader starts it, here in this process."""
    shutil.copy(script.__file__, tmp_path / "script.py")
    pd.DataFrame({"y": [1, 0]}).to_parquet(tmp_path / "clean.parquet")
    monkeypatch.chdir(tmp_path)

    def run(splits, *args):
        (tmp_path / "splits.json").write_text(json.dumps(splits), "utf-8")
        monkeypatch.setattr(sys, "argv", ["script.py", *args])
        with pytest.raises(SystemExit) as ended:
            runpy.run_path("script.py", run_name="__main__")
        return ended.value.code

    before = {"rows": 2, "sealed": "AA==", "runs": {}}
    assert run(before) == 2  # it says how to name the table
    assert run(before, "clean.parquet") == 0
    enclosed = {**before, "table": "clean.parquet", "blank": {"y": "int64"}}
    assert run(enclosed) == 0
    # a check on a column as it was recorded is never told as run when the package lacks the column
    capsys.readouterr()
    recorded = {"d-sealed-as_recorded-y": {"design": "d", "part": "sealed", "as_recorded": "y"}}
    assert run(enclosed | {"forks": recorded}) == 0
    told = "NOT RUN: it reads y as it was recorded" in capsys.readouterr().out
    assert told is (script is rerun_package)
    # nor when it is asked for by name on a copy of the very table that lacks it
    sha = hashlib.sha256((tmp_path / "clean.parquet").read_bytes()).hexdigest()
    if script is rerun_package:
        name = "d-sealed-as_recorded-y"
        assert run(before | {"forks": recorded, "clean_sha256": sha}, "clean.parquet", name) == 0
        assert f'<that table> "{name}"' in capsys.readouterr().out
    shutil.copy(tmp_path / "clean.parquet", tmp_path / "other.parquet")
    capsys.readouterr()
    told = [run(enclosed, x) == 0 and "not the table" in capsys.readouterr().out
            for x in ("./clean.parquet", "other.parquet")]  # fmt: skip
    assert told == [False, script is rerun_package]
