"""A comparison fork that adds every column that may adjust is reported and never costs a point:
the experiment design stage says a wide set may hold a mediator or a collider. Another comparison
fork that places the effect elsewhere still does."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from logos_execution.report.judge import adjustment_flip_note


def _program(experiment_id, covariates):
    return {
        "experiment_id": experiment_id,
        "exposure": ["x"],
        "outcome": ["y"],
        "covariates": covariates,
        "sesoi": None,
    }


def _estimate(experiment_id, value):
    return {
        "experiment_id": experiment_id,
        "estimate": {"value": value, "ci_low": value - 0.1, "ci_high": value + 0.1},
    }


@pytest.mark.parametrize(
    ("fork", "flips"),
    [("wide_adjustment", False), ("pre_exposure_columns", True)],
)
def test_only_a_comparison_other_than_the_wide_set_costs_a_point(fork, flips):
    other = f"H1-fork-{fork}"
    plan = SimpleNamespace(
        hypotheses=[{"id": "H1", "program": _program("H1-main", ["a"]), "decision_rule": {}}],
        robustness={
            "H1": {
                "forks": [
                    {"name": fork, "comparison": True, "program": _program(other, ["a", "b"])}
                ]
            }
        },
    )
    results = {"H1-main": _estimate("H1-main", 0.2), other: _estimate(other, -0.5)}
    assert (adjustment_flip_note(plan, "H1", results) is not None) is flips
