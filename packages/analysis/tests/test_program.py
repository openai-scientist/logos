import json
from pathlib import Path

import numpy as np
from logos_contract.artifacts import IndexedExperiment
from logos_contract.jobs import Estimate

from logos_analysis.program import (
    compile_program,
    estimate_program,
    golden,
    prepare,
    program_sha256,
    significant,
)
from tests.helpers import SEED, experiment, make_card, survey

PLAN = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "so2025" / "analysis_plan.json"


def card():
    return make_card("a" * 64)


def program(**changes) -> IndexedExperiment:
    return experiment(rows="all", **changes)


def test_compile_program_gives_the_estimate_or_the_reason():
    frame = survey()
    good = compile_program(program(), card(), frame, SEED)
    assert isinstance(good, Estimate)
    assert compile_program(program(outcome=["absent"]), card(), frame, SEED) == "missing_variable"


def test_prepare_uses_all_rows_unless_told_which_to_keep():
    frame = survey()
    everything = prepare(program(), card(), frame, SEED)
    half = np.arange(len(frame)) % 2 == 0
    some = prepare(program(), card(), frame, SEED, keep=half)
    assert len(some.frame) < len(everything.frame)
    assert isinstance(prepare(program(outcome=["absent"]), card(), frame, SEED), str)


def test_estimate_program_is_the_estimate_of_the_prepared_analysis():
    analysis = prepare(program(), card(), survey(), SEED)
    assert estimate_program(analysis) == compile_program(program(), card(), survey(), SEED)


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


def test_program_digest_follows_the_program():
    assert program_sha256(program()) == program_sha256(program())
    assert program_sha256(program()) != program_sha256(program(covariates=["age"]))
    assert len(program_sha256(program())) == 64


def test_the_digests_of_the_committed_plan_are_those_of_its_programs():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    diagnosed = plan["design_diagnosis"]["hypotheses"]
    assert plan["hypotheses"]
    for hypothesis in plan["hypotheses"]:
        row = IndexedExperiment.model_validate(hypothesis["program"])
        assert program_sha256(row) == diagnosed[hypothesis["id"]]["program_sha256"]
