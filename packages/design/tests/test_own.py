"""Unfitted, reproducible in-fold methods outside the ED menu."""

import pytest

from logos_design import fill
from logos_design.check import alignment, report, static
from logos_design.model import OwnMethod
from logos_design.runfn import source
from logos_design.standard import load
from tests.fixtures import bank_data, bank_decisions, bank_question


def _made():
    return fill(
        bank_question(),
        bank_data(),
        bank_decisions(
            arms=["model:logistic_regression", "own:tree"],
            own_methods=[
                OwnMethod(
                    id="tree",
                    kind="model",
                    label="Small decision tree",
                    learns=True,
                    why="Test a shallow nonlinear alternative.",
                )
            ],
        ),
    )


def _facts(protocol):
    return {
        "configs": [
            {
                "id": c.id,
                "unfitted": True,
                "columns": protocol.features,
                "seed": 19,
                "predictions": 100,
                "structure": [],
                "own": {"tree": []},
                "folds": 1,
            }
            for c in protocol.matrix
        ]
    }


def test_outside_model_is_in_the_matrix_and_lowers_ceiling():
    protocol = _made().protocol
    assert protocol.ceiling.level == "exploration"
    assert any(c.model == "own:tree" for c in protocol.matrix)
    assert "OWN" in source(protocol)


@pytest.mark.parametrize("finding", ["fitted at build", "not in Pipeline", "unstable parameters"])
def test_own_alignment_rejects_bad_runtime_evidence(finding):
    protocol = _made().protocol
    facts = _facts(protocol)
    facts["configs"][-1]["own"]["tree"] = [finding]
    problems = alignment(protocol, facts, load())
    assert any(finding in problem.message for problem in problems)


def test_own_source_cannot_access_files_or_fit_before_the_fold():
    protocol = _made().protocol
    bad = source(protocol) + '\nloaded = open("outside")\n'
    assert static(bad)
    bad = source(protocol) + "\nmodel = get_model().fit(X, y)\n"
    assert static(bad)


def test_own_rejects_unplanned_columns():
    protocol = _made().protocol
    facts = _facts(protocol)
    facts["configs"][-1]["columns"] = [*protocol.features, "duration"]
    assert any("outside" in p.message for p in alignment(protocol, facts, load()))


def test_own_model_may_preprocess_inside_its_pipeline():
    protocol = _made().protocol
    facts = _facts(protocol)
    record = facts["configs"][-1]
    record["structure"] = [
        {"path": path, "class": name, "params": {}}
        for path, name in (
            ("root/prepare/impute", "SimpleImputer"),
            ("root/prepare/encode", "OneHotEncoder"),
            ("root/model/scale", "StandardScaler"),
        )
    ]
    assert not any(
        problem.field == f"matrix.{record['id']}" for problem in alignment(protocol, facts, load())
    )


def test_own_twin_and_budget_fail_closed():
    protocol = _made().protocol
    facts = _facts(protocol)
    facts["configs"][-1]["seconds"] = 10_000
    scores = {
        "configs": {
            c.id: [
                {
                    "n": 1000,
                    "repeat": 0,
                    "fold": 0,
                    "average_precision": 0.1 if c.role == "baseline" else 0.95,
                    "prevalence": 0.1,
                }
            ]
            for c in protocol.matrix
        }
    }
    result = report(protocol, facts, scores, run_source=source(protocol), sent={}, attempt=1)
    assert any(p.blocking and p.code == "EX-ED-13" for p in result.problems)
    assert any(p.blocking and p.code == "BR-ED-08" for p in result.problems)


def test_a_run_on_the_real_outcome_is_not_held_to_chance():
    """I16: Execution's development run of a prior-corrected model that predicted the outcome
    well was read as a leak by the check meant for the dry run's shuffled twin."""
    protocol = _made().protocol
    facts = _facts(protocol)
    scores = {
        "configs": {
            c.id: [{"n": 1000, "repeat": 0, "fold": 0, "average_precision": 0.95,
                    "prevalence": 0.1}]
            for c in protocol.matrix
        }
    }  # fmt: skip
    twin = report(protocol, facts, scores, run_source=source(protocol), sent={}, attempt=1)
    real = report(
        protocol, facts, scores, run_source=source(protocol), sent={}, attempt=1, twin=False
    )
    assert any(p.code == "BR-ED-08" for p in twin.problems)
    assert not any(p.code == "BR-ED-08" for p in real.problems)
