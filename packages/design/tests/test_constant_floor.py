"""The harness writes a constant prediction for every split of every run (the mean of the
outcome of the training rows), and the scorer scores it beside the plan's models: what any
model must beat, whatever configurations the plan names (live run I08 had no such floor and
compared models that ranked at chance)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

import logos_design

SANDBOX = Path(logos_design.__file__).parent / "sandbox"


def _function(source: str, names: tuple[str, ...], scope: dict) -> dict:
    tree = ast.parse(source)
    wanted = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign))
        and (
            getattr(n, "name", None) in names
            or any(getattr(t, "id", None) in names for t in getattr(n, "targets", []))
        )
    ]
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "sandbox", "exec"), scope)  # noqa: S102
    return scope


def test_each_split_gets_the_mean_of_its_training_rows_and_the_scorer_scores_it(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    y = np.array([0, 0, 0, 1, 0, 1, np.nan, 1, 1, 0, 1, 1], dtype=float)
    every = [
        (0, 0, 1, np.arange(0, 4), np.arange(4, 8)),
        (0, 1, 1, np.arange(0, 8), np.arange(8, 12)),
    ]
    plan = {"question_type": "predict", "kind": "binary", "metrics": ["roc_auc", "brier",
            "calibration_slope"]}  # fmt: skip
    harness = _function((SANDBOX / "harness.py").read_text("utf-8"), ("constant_floor",),
                        {"np": np, "pd": pd, "PLAN": plan})  # fmt: skip
    harness["constant_floor"](y, every)
    floor = pd.read_parquet("floor.parquet")
    # the row without an outcome is neither learned from nor scored
    assert sorted(floor.row) == [4, 5, 7, 8, 9, 10, 11]
    assert floor[floor.fold == 0].value.unique().tolist() == [0.25]
    assert np.allclose(floor[floor.fold == 1].value.unique(), [3 / 7])

    import os

    scorer = _function(
        (SANDBOX / "score.py").read_text("utf-8"),
        ("score_config", "metric", "roc_auc", "RECALIBRATION", "_recalibration", "_logit",
         "Separated"),  # fmt: skip
        {"np": np, "pd": pd, "os": os, "PLAN": plan},
    )
    truth = pd.DataFrame({"row": np.arange(len(y)), "y": y}).set_index("row")
    first, second = scorer["score_config"](
        {"id": "floor"}, truth, "floor.parquet", skip=scorer["RECALIBRATION"]
    )
    assert first["roc_auc"] == 0.5 and second["roc_auc"] == 0.5  # it ranks no row above another
    assert np.isclose(first["brier"], np.mean((np.array([0, 1, 1]) - 0.25) ** 2))
    assert "calibration_slope" not in first  # a constant has no slope to fit


def test_a_clustering_has_no_constant_to_beat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    harness = _function((SANDBOX / "harness.py").read_text("utf-8"), ("constant_floor",),
                        {"np": np, "pd": pd, "PLAN": {"question_type": "cluster"}})  # fmt: skip
    harness["constant_floor"](np.zeros(4), [(0, 0, 1, np.arange(2), np.arange(2, 4))])
    assert not Path("floor.parquet").exists()
