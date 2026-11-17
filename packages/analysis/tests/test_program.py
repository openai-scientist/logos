import json
from pathlib import Path

from logos_contract.artifacts import IndexedExperiment

from logos_analysis.program import (
    golden,
    program_sha256,
    significant,
)
from tests.helpers import SEED, experiment, make_card, survey

PLAN = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "so2025" / "analysis_plan.json"


def card():
    return make_card("a" * 64)


def program(**changes) -> IndexedExperiment:
    return experiment(rows="all", **changes)


def test_golden_digest_is_identical_across_calls_and_changes_with_the_program():
    frame = survey()
    first = golden(program(), card(), frame, SEED)
    assert first == golden(program(), card(), frame, SEED)
    assert len(first["sha256"]) == 64
    other = golden(program(family="linear_regression", covariates=["age"]), card(), frame, SEED)
    assert other["sha256"] != first["sha256"]
    missing = golden(program(outcome=["absent"]), card(), frame, SEED)
    assert missing["estimate"] == {"not_computed": "missing_variable"}


def test_golden_numbers_have_ten_significant_digits():
    estimate = golden(program(), card(), survey(), SEED)["estimate"]
    assert estimate["value"] == float(f"{estimate['value']:.10g}")
    assert significant(1.23456789012345) == 1.23456789
    assert significant("text") == "text"


def test_the_digests_of_the_committed_plan_are_those_of_its_programs():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    diagnosed = plan["design_diagnosis"]["hypotheses"]
    assert plan["hypotheses"]
    for hypothesis in plan["hypotheses"]:
        row = IndexedExperiment.model_validate(hypothesis["program"])
        assert program_sha256(row) == diagnosed[hypothesis["id"]]["program_sha256"]
