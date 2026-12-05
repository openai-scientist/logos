"""The second computation of each main estimate: it runs before the post, agrees on a clean run,
shows a defect planted in the first path as ``differs``, names a family
it does not cover as ``unproven``, and leaves no number in the workspace before the unseal."""

import json

import numpy as np
import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment, Transform

from logos_execution import programs
from logos_execution.branches import MERGES
from logos_execution.data.results import program_result as real_program_result
from logos_execution.data.tables import part_rows
from logos_execution.report.assessment import with_layers
from logos_execution.second_path import DIFFERS, EQUAL, UNPROVEN, compare_estimates, second_path
from logos_execution.workspace import card_for, held, plan_of, put
from tests.data.builders import program as make_program
from tests.support import world


def posted(ctx, entry_id):
    return ctx.platform.entries[entry_id].result


def run_world(folder, monkeypatch=None, bend=None):
    """A prepared world; with ``bend``, the first path of that hypothesis's main program is
    wrong by one percent in its estimate."""
    if bend is not None:

        def bent(*args, **kwargs):
            result = real_program_result(*args, **kwargs)
            if kwargs.get("kind") == "main" and result["hypothesis_id"] == bend:
                result["estimate"]["value"] *= 1.01
            return result

        monkeypatch.setattr(programs, "program_result", bent)
    return world.prepared(world.build(folder))


@pytest.mark.parametrize(
    ("require_site", "rows"), [(False, "confirmation"), (True, "confirmation"), (False, "all")]
)
def test_linear_and_mean_difference_mains_agree_with_their_second_computation(
    tmp_path, require_site, rows
):
    fixture = world.build(tmp_path, h1_complete_on_site=require_site, rows=rows)
    ctx, ws = world.prepared(fixture)
    for entry_id in ("H1-main", "H2-main"):
        found = posted(ctx, entry_id)["second_path"]
        assert found["status"] == EQUAL, found
        assert {f["status"] for f in found["fields"]} == {"match"}
        assert ws.get("envelope")[entry_id]["second_path"] == EQUAL

    # A known site controls eligibility of the main fit. It contributes no model coefficient.
    frame = fixture.frame.iloc[part_rows(fixture.labels, rows)]
    if require_site:
        assert frame["site"].isna().any()
        frame = frame[frame["site"].notna()]
    assert "site" not in ws_program(ws)["covariates"]
    matrix = np.column_stack([np.ones(len(frame)), frame["group"] == "b", frame["age"]])
    expected = np.linalg.lstsq(matrix, frame["y"], rcond=None)[0][1]
    estimate = posted(ctx, "H1-main")["estimate"]
    assert estimate["n_used"] == len(frame)
    assert estimate["value"] == pytest.approx(expected)


def logistic(ctx, ws):
    """group by age: a logistic regression on columns of the first hypothesis's release."""
    program = make_program(
        "H1-main",
        family="logistic_regression",
        outcome=["group"],
        exposure=["age"],
        covariates=[],
        reference_level=None,
        event_level="b",
        hypothesis_ids=["H1"],
        rows="confirmation",
    )
    found = held(ctx, ws)
    result = real_program_result(
        program,
        card_for(ctx, ws, "H1", []),
        found.primary,
        part_rows(found.labels, "confirmation"),
        1,
        12,
    )
    result.pop("seconds")
    return program.model_dump(mode="json"), result


def test_a_logistic_main_agrees_and_a_defect_in_the_first_path_differs(tmp_path):
    ctx, ws = run_world(tmp_path)
    program, result = logistic(ctx, ws)
    assert result["estimate"]["metric"] == "log_odds_ratio"
    assert second_path(ctx, ws, program, result)["status"] == EQUAL
    result["estimate"]["value"] *= 1.01
    found = second_path(ctx, ws, program, result)
    assert found["status"] == DIFFERS and "value" in found["reason"]


def test_a_family_the_second_path_does_not_cover_is_unproven_and_named(tmp_path):
    ctx, ws = run_world(tmp_path)
    program = IndexedExperiment.model_validate(ws_program(ws))
    program = program.model_copy(update={"family": AnalysisFamily.mcnemar}).model_dump(mode="json")
    found = second_path(ctx, ws, program, posted(ctx, "H1-main"))
    assert found["status"] == UNPROVEN and "mcnemar" in found["reason"]


def ws_program(ws):
    return next(h for h in ws.get("plan")["hypotheses"] if h["id"] == "H1")["program"]


def numbers_of(second):
    return {repr(f["recomputed"]) for f in second["fields"] if isinstance(f["recomputed"], float)}


def test_no_number_of_the_second_path_is_in_the_workspace_before_the_unseal(tmp_path):
    ctx, ws = run_world(tmp_path)
    numbers = numbers_of(posted(ctx, "H1-main")["second_path"])
    assert numbers
    text = "\n".join(json.dumps(ws.get(name), default=str) for name in ws.names())
    assert not [n for n in numbers if n in text]
    # positive control: the matcher finds a number that is there
    assert [n for n in numbers if n in text + " " + " ".join(numbers)]
    assert [n for n in numbers if n in json.dumps(posted(ctx, "H1-main"))]


def test_an_amended_main_has_a_second_computation_and_is_supported_only_when_it_is_equal(tmp_path):
    ctx, ws = run_world(tmp_path)
    program = IndexedExperiment.model_validate(ws_program(ws))
    amendment = {"entry_id": programs.amended_entry("H1-main"), "program": {}}
    amended = programs.compute_amended(ctx, ws, program, amendment)
    assert amended["second_path"]["status"] == EQUAL

    def assessed(result):
        verdicts = [{"experiment_id": "H1-main", "hypothesis_id": "H1", "verdict": "supported"}]
        (found,) = with_layers(plan_of(ws), verdicts, {"H1-main": result}, [], [])
        return found["assessment"]

    assert assessed(amended)["value"] == "supported"
    # positive control: the same amended result, with its second computation unproven or absent,
    # is not confirmed
    unproven = {**amended, "second_path": {"status": UNPROVEN, "reason": "no file was sent"}}
    assert (assessed(unproven)["value"], assessed(unproven)["codes"]) == (
        "inconclusive",
        ["not_computed"],
    )
    absent = {k: v for k, v in amended.items() if k != "second_path"}
    assert assessed(absent)["reason"].startswith("computed once:")


def test_a_program_run_with_the_sparse_branch_merge_has_a_second_computation(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path, h1_covariates=("age", "site")))
    slot = programs.slot_of(plan_of(ws), "H1-main")
    assert slot is not None
    merge = Transform(kind="collapse", variables=["site"], levels=["s", "e"])
    put(ws, MERGES, {"H1-main": [merge.model_dump(mode="json")]})
    found = programs.compute(ctx, ws, slot)["second_path"]
    assert found["status"] == EQUAL, found
    assert {f["status"] for f in found["fields"]} == {"match"}


def _estimate(n_used):
    return {
        "value": 0.8,
        "ci_low": 0.5,
        "ci_high": 1.1,
        "ci90_low": 0.55,
        "ci90_high": 1.05,
        "n_used": n_used,
    }


def test_two_paths_with_one_coefficient_differ_when_one_counts_measurements_and_one_persons():
    facts = {"n_rows": 120, "n_units": 40}
    # the first path counts persons, the second measurements; coefficient and intervals are equal
    found = compare_estimates(_estimate(40), _estimate(120), 1e-6, facts, facts)
    assert found["status"] == DIFFERS
    assert {f["field"]: f["status"] for f in found["fields"]}["unit"] == "mismatch"
    assert {f["field"]: f["status"] for f in found["fields"]}["value"] == "match"
    assert "unit" in found["reason"]
    unit = [f for f in found["fields"] if f["field"] == "unit"][0]
    assert unit["unit_basis"] == "inferred_from_counts"
    # control: both count persons
    same = compare_estimates(_estimate(40), _estimate(40), 1e-6, facts, facts)
    assert same["status"] == EQUAL
    assert {f["field"]: f["status"] for f in same["fields"]}["unit"] == "match"
    # control: a table with no repeated unit has no unit field and is judged as before
    plain = compare_estimates(
        _estimate(120), _estimate(120), 1e-6, {"n_rows": 120}, {"n_rows": 120}
    )
    assert plain["status"] == EQUAL and "unit" not in {f["field"] for f in plain["fields"]}


def test_two_codes_with_one_estimate_and_interval_agree_whatever_test_gave_each_p():
    # a t test against a normal test: the same value, intervals and rows, a different p
    t_test = {**_estimate(120), "p_value": 0.0412}
    normal_test = {**_estimate(120), "p_value": 0.0391}
    facts = {"n_rows": 120}
    assert compare_estimates(t_test, normal_test, 1e-3, facts, facts)["status"] == EQUAL
