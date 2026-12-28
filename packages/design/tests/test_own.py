"""Unfitted, reproducible in-fold methods outside the design menu."""

from logos_design import fill
from logos_design.brief import brief
from logos_design.check import alignment, report, static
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


def test_an_own_model_is_in_the_matrix_and_leaves_the_level_to_the_data():
    protocol = _made().protocol
    assert protocol.ceiling.level == "confirmation"
    assert any(c.model == "own:tree" for c in protocol.matrix)
    assert "OWN" in source(protocol)


def test_own_alignment_rejects_a_method_fitted_before_the_fold():
    finding = "fitted at build"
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


def test_a_long_run_with_an_own_model_is_told_and_its_twin_score_shown():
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
    assert any(not p.blocking and p.code == "OVER_RUN_BUDGET" for p in result.problems)
    # what it scored on the shuffled outcome is shown beside chance, whatever it is
    (seen,) = [p for p in result.problems if p.code == "SHUFFLED_OUTCOME_SCORES"]
    assert not seen.blocking and result.status != "leak"
    assert "0.95 where guessing gives 0.10 (average precision)" in seen.message
    passed = result.model_copy(update={"status": "passed"})
    p = _made(dry=passed).protocol
    assert seen.message in p.limits
    # a person meets it first among the weak points of the page they lock
    (weak,) = [x for x in brief(p)["sections"] if x["id"] == "unsure"]
    assert weak["blocks"][0]["items"][0] == seen.message
