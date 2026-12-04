"""The sandbox harness scores a search bundle itself: the diagnostics are computed from the
predictions the bundle's hooks gave for held-out rows, against closed forms. The harness runs
in-process here; it is the file the sandbox image holds."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "sandbox" / "harness.py"
_SPEC = importlib.util.spec_from_file_location("sandbox_harness", _PATH)
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)

N = 40
OUTCOME, EXPOSURE = "y", "a"


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "y": rng.normal(5, 2, N),
            "a": (np.arange(N) % 4 == 0).astype(int),  # 10 exposed of 40
            "x": rng.normal(0, 1, N),
        }
    )


def hooks(**override):
    """A bundle that predicts the training mean of the outcome and of the exposure."""
    names = {
        "fit_outcome": lambda train: float(train[OUTCOME].mean()),
        "predict_outcome": lambda model, test: np.full(len(test), model),
        "fit_exposure": lambda train: float(train[EXPOSURE].mean()),
        "predict_exposure": lambda model, test: np.full(len(test), model),
        **override,
    }
    return type("Bundle", (), {k: staticmethod(v) for k, v in names.items()})


def search(folds: int = N, exposure: str | None = EXPOSURE) -> dict:
    return {
        "outcome": OUTCOME,
        "exposure": exposure,
        "folds": folds,
        "seed": 1,
        "overlap_bounds": [0.05, 0.95],
    }


def test_a_continuous_exposure_has_no_overlap_or_balance_and_says_why():
    data = frame().assign(a=lambda d: d["x"] * 2)
    found = harness.diagnose(hooks(), data, search(folds=4))
    assert found["overlap_outside_share"] is None and found["smd_max"] is None
    assert found["not_applicable"] == {
        "overlap_outside_share": "exposure_not_binary",
        "smd_max": "exposure_not_binary",
    }
    assert found["exposure_cv_loss"] > 0
    # positive control: a binary exposure measures both
    binary = harness.diagnose(hooks(), frame(), search(folds=4))
    assert binary["overlap_outside_share"] is not None and binary["smd_max"] is not None
    assert binary["not_applicable"] == {}


@pytest.mark.parametrize(
    ("yes", "no", "exposed_is_yes"),
    [("yes", "no", True), ("a", "b", False)],  # the level that sorts last is the exposed one
)
def test_a_coded_binary_exposure_gives_the_overlap_and_balance_of_its_0_1_coding(
    yes, no, exposed_is_yes
):
    data = frame()
    coded = data.assign(a=np.where(data["a"] == 1, yes, no))
    # a constant probability of 0.97 for the exposed level: every row is outside the bounds, and
    # the weights are constant within a group, so the balance is the plain standardised gap of x
    constant = {
        "fit_exposure": lambda train: 0.97,
        "predict_exposure": lambda model, test: np.full(len(test), model),
    }
    found = harness.diagnose(hooks(**constant), coded, search(folds=4))
    x = data["x"].to_numpy()
    group = data["a"].to_numpy() == 1
    spread = math.sqrt((np.var(x[group], ddof=1) + np.var(x[~group], ddof=1)) / 2)
    assert found["smd_max"] == pytest.approx(abs(x[group].mean() - x[~group].mean()) / spread)
    assert found["overlap_outside_share"] == 1.0
    hit = group if exposed_is_yes else ~group
    assert found["exposure_cv_loss"] == pytest.approx(
        float(-np.mean(np.where(hit, math.log(0.97), math.log(0.03))))
    )
    assert found["status"] == {
        "exposure_cv_loss": "computed",
        "overlap_outside_share": "computed",
        "smd_max": "computed",
    }
    assert found["not_applicable"] == {} and found["fold_failures"] == 0


def test_a_measure_that_could_apply_but_was_not_computed_says_so_and_never_reads_as_zero():
    data = frame().assign(
        a=lambda d: np.where(d["a"] == 1, "yes", np.where(d.index < 20, "no", "n"))
    )
    found = harness.diagnose(hooks(), data, search(folds=4))  # three levels: no 0/1 coding
    assert found["overlap_outside_share"] is None and found["smd_max"] is None
    assert found["status"] == dict.fromkeys(
        ("exposure_cv_loss", "overlap_outside_share", "smd_max"), "not_computed"
    )
    assert set(found["status_reason"].values()) == {"exposure_levels"}
    # control: an exposure that does not exist is not_applicable, not not_computed
    none = harness.diagnose(hooks(), frame(), search(folds=4, exposure=None))
    assert set(none["status"].values()) == {"not_applicable"}
    # a group too small to judge is indeterminate
    few = frame().assign(a=lambda d: (d.index == 0).astype(int))
    found = harness.diagnose(hooks(), few, search(folds=4))
    assert found["status"]["smd_max"] == "indeterminate"
    assert found["status_reason"]["smd_max"] == "too_few_rows"


def test_the_cv_losses_equal_the_closed_form_of_leave_one_out_means():
    data = frame()
    found = harness.diagnose(hooks(), data, search())
    y, a = data[OUTCOME].to_numpy(), data[EXPOSURE].to_numpy()
    # leaving row i out, the training mean is (S - y_i) / (n - 1)
    assert found["outcome_cv_loss"] == pytest.approx(
        (N / (N - 1)) ** 2 * float(np.mean((y - y.mean()) ** 2))
    )
    p = (a.sum() - a) / (N - 1)
    assert found["exposure_cv_loss"] == pytest.approx(
        float(-np.mean(a * np.log(p) + (1 - a) * np.log(1 - p)))
    )
    assert (found["converged"], found["fold_failures"], found["folds"]) == (True, 0, N)
    # held-out probabilities are 9/39 or 10/39: all inside the overlap bounds
    assert found["overlap_outside_share"] == 0.0


def test_a_fold_the_hooks_cannot_fit_is_counted_and_never_hidden():
    def fails_on_small_train(train):
        if len(train) == N - 1:
            raise ValueError("no")
        return 0.0

    found = harness.diagnose(hooks(fit_outcome=fails_on_small_train), frame(), search(folds=4))
    assert found["fold_failures"] == 0  # four folds of ten rows leave 30 to train on, not 39
    found = harness.diagnose(hooks(fit_outcome=fails_on_small_train), frame(), search())
    assert (found["converged"], found["fold_failures"]) == (False, N)
    assert found["outcome_cv_loss"] is None


def test_a_hook_that_returns_the_wrong_shape_fails_its_folds():
    short = {"predict_outcome": lambda model, test: np.zeros(len(test) - 1)}
    found = harness.diagnose(hooks(**short), frame(), search(folds=4, exposure=None))
    assert (found["converged"], found["fold_failures"]) == (False, 4)


def test_an_overlap_violation_is_measured_from_held_out_probabilities():
    data = frame()
    extreme = {"predict_exposure": lambda model, test: np.full(len(test), 0.99)}
    found = harness.diagnose(hooks(**extreme), data, search(folds=4))
    assert found["overlap_outside_share"] == 1.0
    assert found["exposure_cv_loss"] == pytest.approx(
        float(-np.mean(data[EXPOSURE] * math.log(0.99) + (1 - data[EXPOSURE]) * math.log(1 - 0.99)))
    )
