"""The scorer's calibration slope: separated classes give no number, not a runaway one."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCORE = Path(__file__).resolve().parents[1] / "src" / "logos_design" / "sandbox" / "score.py"


@pytest.fixture
def score(tmp_path, monkeypatch):
    # the module scores on import: a plan with nothing to score lets it load
    (tmp_path / "plan.json").write_text(json.dumps({"returns": "platform_method"}))
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("sandbox_score", SCORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_overlapping_prediction_has_a_finite_slope(score):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300).astype(float)
    p = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, 300), 0.01, 0.99)
    slope = score.metric("calibration_slope", y, p)
    assert np.isfinite(slope) and 0 < slope < 20


@pytest.mark.parametrize("name", ["calibration_slope", "calibration_intercept"])
def test_separated_classes_have_no_slope(score, name):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200).astype(float)
    p = np.where(y == 1, 0.6, 0.4) + rng.normal(0, 0.01, 200)
    with pytest.raises(score.Separated):
        score.metric(name, y, p)
