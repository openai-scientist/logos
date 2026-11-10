import json
from pathlib import Path

import pytest
from logos_contract import AnalysisPlan
from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff_dataset import Finding

from logos_execution.data.controls import negative_control_program
from tests.data.builders import card, variable

PLAN = AnalysisPlan.model_validate(
    json.loads(
        (
            Path(__file__).parents[4] / "eval" / "fixtures" / "so2025" / "analysis_plan.json"
        ).read_text(encoding="utf-8")
    )
)


def _program(hid: str) -> IndexedExperiment:
    found = next(h for h in PLAN.hypotheses if h["id"] == hid)
    return IndexedExperiment.model_validate(found["program"])


def _control_card(measure: str):
    return card(variable("AIAcc", 0, measure, () if measure == "scale" else ("high", "low")))


def test_a_categorical_control_of_h1_is_a_chi_square_on_the_same_population():
    main = _program("H1")
    found, derivation = negative_control_program(main, "AIAcc", _control_card("ordinal"))
    assert found.experiment_id == "H1-negative-control"
    assert found.outcome == ["AIAcc"]
    assert found.exposure == main.exposure
    assert found.population == main.population
    assert found.family.value == "chi_square"
    assert found.covariates == []
    assert found.transforms == []
    assert derivation["kind"] == "categorical"
    assert derivation["dropped_covariates"] == main.covariates
    assert derivation["dropped_transforms"][0]["into"] == "JobSat_score"


def test_a_numeric_control_of_h2_keeps_the_family_and_the_covariates():
    main = _program("H2")
    found, derivation = negative_control_program(main, "AIAcc", _control_card("scale"))
    assert found.experiment_id == "H2-negative-control"
    assert found.family == main.family
    assert found.covariates == main.covariates
    assert found.transforms == []  # the log of the old outcome goes with it
    assert derivation["kind"] == "numeric"
    assert derivation["dropped_covariates"] == []


def test_a_transform_of_another_variable_stays():
    main = _program("H1")
    body = main.model_dump(mode="json")
    body["transforms"].append({"kind": "log", "variables": ["WorkExp"], "into": "logexp"})
    kept = IndexedExperiment.model_validate(body)
    found, _ = negative_control_program(kept, "AIAcc", _control_card("scale"))
    assert [t.into for t in found.transforms] == ["logexp"]


def test_a_variable_the_card_does_not_describe_is_refused():
    with pytest.raises(ValueError, match="AIAcc"):
        negative_control_program(_program("H1"), "AIAcc", card(variable("other", 0, "scale")))


def _snapshot(*, findings=(), dictionary=()):
    from logos_contract.handoff import DatasetSnapshot

    return DatasetSnapshot(
        id="snap",
        version=1,
        fitness="fit",
        dictionary=list(dictionary),
        findings=list(findings),
    )


def _near_copy(*columns: str) -> Finding:
    return Finding(id="copy", check_id="near_copy", category="plausibility", columns=list(columns))


def test_a_near_copy_of_the_outcome_is_refused_as_a_control():
    from logos_execution.data.controls import control_problem

    main = _program("H1")
    snapshot = _snapshot(findings=[_near_copy("asking", main.outcome[0])])
    assert "near copy" in control_problem(snapshot, main, "asking")
    # a column that is not a copy of anything the program uses stays allowed
    assert control_problem(snapshot, main, "AIAcc") is None


def test_a_near_copy_of_the_exposure_is_refused_as_a_control():
    from logos_execution.data.controls import control_problem

    main = _program("H1")
    snapshot = _snapshot(findings=[_near_copy(main.exposure[0], "twin")])
    assert "near copy" in control_problem(snapshot, main, "twin")


def test_a_key_column_is_refused_as_a_control():
    from logos_execution.data.controls import control_problem

    main = _program("H1")
    snapshot = _snapshot(dictionary=[{"column": "student_id", "role": "key"}])
    assert "key column" in control_problem(snapshot, main, "student_id")
    assert control_problem(_snapshot(), main, "student_id") is None


def test_a_refused_control_raises_no_flag_in_the_judgement():
    # the flag itself still fires for an accepted control (positive control of the matcher)
    from logos_execution.report.judge import flags

    result = {"hypothesis_id": "H1", "estimate": {"p_value": 0.001}}
    assert "negative_control_associated" in flags("H1", "supported", None, [], result, 0.05)
    assert "negative_control_associated" not in flags("H1", "supported", None, [], None, 0.05)
