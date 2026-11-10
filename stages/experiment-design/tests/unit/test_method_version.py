"""A program records the method version of its family when the family has a method contract. A
program of any other family is written as before, so it and the plan that holds it hash as
before."""

import hashlib
import json
from importlib.metadata import version

from logos_analysis.program import program_sha256
from logos_analysis.registry.contract import CONTRACTS
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

from logos_experiment_design import programs
from logos_experiment_design.plan import _hypothesis
from tests.support import world
from tests.support.world import call


def _programmed(ctx, ws):
    assert "error" not in call(ctx, ws, "show_levels", **world.LEVELS)
    assert "error" not in call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    for program in (world.PROGRAMS[0], world.PROGRAMS[2]):
        assert call(ctx, ws, "set_program", **program)["ok"]


def test_a_program_of_a_contract_family_records_its_method_version(fresh):
    ctx, ws = fresh
    _programmed(ctx, ws)
    stored = ws.get("programs")
    expected = CONTRACTS[AnalysisFamily.linear_regression].version
    assert stored["H1"]["family"] == "linear_regression"
    assert stored["H1"]["method_version"] == expected
    entry = next(h for h in ws.get("hypotheses") if h["id"] == "H1")
    assert _hypothesis(ws, entry)["program"]["method_version"] == expected


def test_a_program_without_a_contract_family_is_written_and_hashed_as_before(fresh):
    ctx, ws = fresh
    _programmed(ctx, ws)
    stored = ws.get("programs")["H3"]
    assert stored["family"] == "anova"
    assert "method_version" not in stored
    entry = next(h for h in ws.get("hypotheses") if h["id"] == "H3")
    planned = _hypothesis(ws, entry)["program"]
    assert "method_version" not in planned
    # the digest a program had before programs could record a method version
    body = {"program": planned, "logos_analysis": version("logos-analysis")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    before = hashlib.sha256(text.encode()).hexdigest()
    assert program_sha256(IndexedExperiment.model_validate(planned)) == before


def test_a_program_that_changes_family_takes_the_version_of_the_new_family():
    linear = {"family": "linear_regression", "method_version": 99}
    assert programs.versioned(linear)["method_version"] == (
        CONTRACTS[AnalysisFamily.linear_regression].version
    )
    assert "method_version" not in programs.versioned({**linear, "family": "rank_difference"})
