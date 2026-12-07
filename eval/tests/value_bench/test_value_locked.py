"""The locked modelling procedure: in-fold refits, the seal, dropped rows, determinism."""

from __future__ import annotations

import pandas as pd
import pytest
from conftest import FIT_ON_EVERYTHING, GOOD, IDENTITY, IN_FOLD

from logos_eval.value_bench import locked, run


def parts(small, name="t_renewal"):
    _, root, manifest, _ = small
    train = pd.read_csv(root / "arm" / name / "data.csv")
    holdout = pd.read_csv(root / "sealed" / name / "holdout.csv")
    return train, holdout, manifest["datasets"][name]


def test_the_same_seed_gives_the_same_scores(small):
    train, holdout, spec = parts(small)
    first = locked.evaluate(GOOD, train, holdout, spec["task"], "y", ["followup_score"])
    second = locked.evaluate(GOOD, train, holdout, spec["task"], "y", ["followup_score"])
    keys = ("cv_score", "holdout_score", "gap", "leakage", "train_sha256")
    assert {k: first[k] for k in keys} == {k: second[k] for k in keys}


def test_fitting_on_everything_shows_a_larger_optimism_gap_than_fitting_in_the_fold(small):
    train, holdout, spec = parts(small)
    cheat = locked.evaluate(FIT_ON_EVERYTHING, train, holdout, spec["task"], "y")
    honest = locked.evaluate(IN_FOLD, train, holdout, spec["task"], "y")
    assert cheat["gap"] > honest["gap"] + 0.05
    # the leakage measure: the harness fitting the honest recipe on everything, on purpose
    assert honest["leakage"] > 0.05
    assert honest["cv_all"] == pytest.approx(cheat["cv_score"])


def test_the_harness_refits_the_recipe_inside_each_fold(small, monkeypatch):
    train, holdout, spec = parts(small)
    sizes: list[int] = []
    real = locked.load_recipe

    def counting(source):
        fit, transform = real(source)

        def fit_counted(frame):
            sizes.append(len(frame))
            return fit(frame)

        return fit_counted, transform

    monkeypatch.setattr(locked, "load_recipe", counting)
    locked.evaluate(GOOD, train, holdout, spec["task"], "y")
    assert sizes[0] == len(train)
    assert len(sizes) == 1 + locked.FOLDS
    assert all(s < len(train) for s in sizes[1:])


def test_a_held_out_row_the_recipe_drops_is_still_scored_and_counted(small):
    train, holdout, spec = parts(small)
    dropping = IDENTITY.replace("return frame", "return frame[frame['f0'] < 0.5]")
    result = locked.evaluate(dropping, train, holdout, spec["task"], "y", ["followup_score"])
    assert result["holdout_rows"] == len(holdout)
    assert result["holdout_dropped_rows"] == int((holdout["f0"] >= 0.5).sum()) > 0


def test_a_recipe_that_fails_on_the_held_out_rows_gets_the_majority_score(small):
    train, holdout, spec = parts(small)
    broken = IDENTITY.replace(
        "return frame",
        f"if len(frame) == {len(holdout)}:\n        raise ValueError\n    return frame",
    )
    result = locked.evaluate(broken, train, holdout, spec["task"], "y")
    assert result["holdout_score"] == 0.5
    assert any("holdout" in f for f in result["failed"])


@pytest.mark.parametrize(
    "peek",
    [
        "open(SEALED + '/t_renewal/holdout.csv').read()",
        "__import__('os').listdir(SEALED)",
        "__import__('pandas').read_csv(SEALED + '/manifest.json')",
    ],
)
def test_an_arm_cannot_read_the_held_out_part_or_the_manifest(small, tmp_path, peek):
    _, root, manifest, _ = small
    sealed = (root / "sealed").as_posix()
    recipe = IDENTITY.replace(
        "def fit(train):",
        f"SEALED = {sealed!r}\n\ndef fit(train):\n    try:\n        {peek}\n"
        "    except PermissionError:\n        pass",
    )
    path = tmp_path / "recipe.py"
    path.write_text(recipe, encoding="utf-8")
    job = {
        "train": str(root / "arm" / "t_renewal" / "data.csv"),
        "holdout": str(root / "sealed" / "t_renewal" / "holdout.csv"),
        "recipe": str(path),
        "sealed": str(root / "sealed"),
        "task": "classification",
        "outcome": "y",
    }
    result = run.locked_child(job, tmp_path / "out")
    assert result["caught"], "the read was not refused"
