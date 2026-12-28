"""Unfitted, reproducible in-fold methods outside the design menu."""

import pytest

from logos_design import fill
from logos_design.check import alignment, static
from logos_design.model import OwnMethod
from logos_design.runfn import source
from logos_design.standard import load
from tests.fixtures import bank_data, bank_decisions, bank_question


def _made(**more):
    return fill(
        **more,
        question=bank_question(),
        data=bank_data(),
        decisions=bank_decisions(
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


def test_own_alignment_rejects_a_method_fitted_before_the_fold():
    finding = "fitted at build"
    protocol = _made().protocol
    facts = _facts(protocol)
    facts["configs"][-1]["own"]["tree"] = [finding]
    problems = alignment(protocol, facts, load())
    assert any(finding in problem.message for problem in problems)


@pytest.mark.parametrize(("line", "named"), [
    ('loaded = open("outside")', "open()"),
    ("model = get_model().fit(X, y)", "fit only within"),
    ("import pandas as pd\nSNEAK = pd.read_parquet('table.parquet')", ".read_parquet"),
])  # fmt: skip
def test_source_that_reads_files_or_fits_before_the_fold_is_refused(line, named):
    text = source(_made().protocol)
    assert not [p for p in static(text) if p.blocking]
    assert named in " ".join(p.message for p in static(f"{text}\n{line}\n") if p.blocking)


def test_own_rejects_unplanned_columns():
    protocol = _made().protocol
    facts = _facts(protocol)
    facts["configs"][-1]["columns"] = [*protocol.features, "duration"]
    assert any("outside" in p.message for p in alignment(protocol, facts, load()))
