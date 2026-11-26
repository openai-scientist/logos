"""What a fork is for, sealed with the plan, decides what its different answer costs: a
``reported_only`` fork never bears on the claim, an ``adjustment_comparison`` fork costs a point,
and a ``robustness_check`` fork raises ``not_robust`` and never the adjustment flip."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from logos_execution.report.judge import adjustment_flip_note, flags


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


def _plan(name, purpose, covariates):
    other = f"H1-fork-{name}"
    plan = SimpleNamespace(
        hypotheses=[{"id": "H1", "program": _program("H1-main", ["a"]), "decision_rule": {}}],
        robustness={
            "H1": {
                "forks": [
                    {
                        "name": name,
                        "purpose": purpose,
                        "program": _program(other, covariates),
                    }
                ]
            }
        },
    )
    results = {"H1-main": _estimate("H1-main", 0.2), other: _estimate(other, -0.5)}
    return plan, results


@pytest.mark.parametrize(
    ("purpose", "covariates", "flips", "not_robust"),
    [
        ("reported_only", ["a", "b"], False, False),
        ("adjustment_comparison", ["a", "b"], True, False),
        ("robustness_check", ["a"], False, True),
    ],
)
def test_the_sealed_purpose_decides_what_a_different_answer_costs(
    purpose, covariates, flips, not_robust
):
    plan, results = _plan("a_fork", purpose, covariates)
    assert (adjustment_flip_note(plan, "H1", results) is not None) is flips
    fork = {
        "hypothesis_id": "H1",
        "verdict": "supported_negative",
        "comparison": purpose != "robustness_check",
    }
    raised = flags("H1", "supported", _estimate("H1-main", 0.2), [fork], None, 0.05)
    assert ("not_robust" in raised) is not_robust
