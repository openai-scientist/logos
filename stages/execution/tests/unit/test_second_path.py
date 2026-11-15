"""The second computation of each main estimate: it runs before the post, agrees on a clean run,
shows a defect planted in the first path as ``differs`` (a gap and a lower grade), names a family
it does not cover as ``unproven``, and leaves no number in the workspace before the unseal."""

import json

import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

from logos_execution import handoff, programs
from logos_execution import second_path as second_path_module
from logos_execution.data.results import program_result as real_program_result
from logos_execution.data.tables import part_rows
from logos_execution.report.assessment import with_layers
from logos_execution.second_path import DIFFERS, EQUAL, UNPROVEN, second_path
from logos_execution.workspace import DataUnavailable, card_for, held, plan_of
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


def test_linear_and_mean_difference_mains_agree_with_their_second_computation(tmp_path):
    ctx, ws = run_world(tmp_path)
    for entry_id in ("H1-main", "H2-main"):
        found = posted(ctx, entry_id)["second_path"]
        assert found["status"] == EQUAL, found
        assert {f["status"] for f in found["fields"]} == {"match"}
        assert ws.get("envelope")[entry_id]["second_path"] == EQUAL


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
    program = program.model_copy(update={"family": AnalysisFamily.kruskal}).model_dump(mode="json")
    found = second_path(ctx, ws, program, posted(ctx, "H1-main"))
    assert found["status"] == UNPROVEN and "kruskal" in found["reason"]


def ws_program(ws):
    return next(h for h in ws.get("plan")["hypotheses"] if h["id"] == "H1")["program"]


def test_a_missing_file_makes_the_second_path_unproven_with_the_reason(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path), with_primary=False)
    # the first path also needs the file, so only the unit is asked here
    found = second_path(ctx, ws, ws_program(ws), {"estimate": {"metric": "x"}})
    assert found["status"] == UNPROVEN and "no file to read" in found["reason"]


def test_a_defect_in_the_first_path_is_a_gap_and_a_lower_grade(tmp_path_factory, monkeypatch):
    clean_ctx, clean_ws = run_world(tmp_path_factory.mktemp("clean"))
    assert world.call(clean_ctx, clean_ws, "request_unseal")["ok"]
    clean = handoff.build_bundle(clean_ws)
    ctx, ws = run_world(tmp_path_factory.mktemp("bent"), monkeypatch, bend="H1")
    assert posted(ctx, "H1-main")["second_path"]["status"] == DIFFERS
    assert world.call(ctx, ws, "request_unseal")["ok"]
    bent = handoff.build_bundle(ws)
    assert not [e for e in clean.robustness if e.get("kind") == "second_path_gap"]
    (gap,) = [e for e in bent.robustness if e.get("kind") == "second_path_gap"]
    assert gap["hypothesis_id"] == "H1" and gap["status"] == DIFFERS
    assert bent.grade["H1"]["points"] == clean.grade["H1"]["points"] - 1
    assert any("two computations differ" in r for r in bent.grade["H1"]["reasons"])
    assert bent.grade["H2"] == clean.grade["H2"]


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


@pytest.mark.parametrize("status", [EQUAL, UNPROVEN])
def test_an_equal_or_unproven_second_path_costs_no_grade_point(status):
    from logos_execution.report.grade import second_path_reason

    assert second_path_reason({"second_path": {"status": status}}) is None
    assert second_path_reason(None) is None
    assert second_path_reason({"second_path": {"status": DIFFERS}}) is not None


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


def test_a_failed_download_is_not_kept_and_the_next_main_tries_again(tmp_path, monkeypatch):
    ctx, ws = run_world(tmp_path)
    program, result = logistic(ctx, ws)
    second_path_module._held.clear()
    real, calls = second_path_module.input_path, []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise DataUnavailable("the download failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(second_path_module, "input_path", flaky)
    first = second_path(ctx, ws, program, result)
    assert first["status"] == UNPROVEN and "the download failed" in first["reason"]
    assert second_path(ctx, ws, program, result)["status"] == EQUAL
    assert len(calls) == 2


def test_only_the_raw_table_of_the_latest_run_is_held(tmp_path_factory):
    second_path_module._held.clear()
    for name in ("first", "second"):
        ctx, _ = run_world(tmp_path_factory.mktemp(name))
    assert [run for run, _ in second_path_module._held] == [ctx.run_id]
