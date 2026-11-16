"""A column that is a copy of the exposure (one is a linear function of the other on the rows
before the lock) is found by code with the outcome-blind ``collinearity`` op, and no adjustment
set holds it: not the default covariates, not a set the agent names, not the wide comparison. The
plan says which column was left out and why.

``RemoteCode`` numbers the two groups of the exposure ``RemoteWork`` one to one; ``RemoteLoose``
follows the same numbers with noise, so it relates to the exposure without being a copy."""

import json

import numpy as np

from logos_experiment_design import adjustment, covariates
from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.dag import barred_reason
from tests.support import world

OUTCOMES = {"JobSat", "ConvertedCompYearly"}


def _column(name: str) -> dict:
    return {
        "column": name,
        "type": "numeric",
        "measure": "scale",
        "meaning": "a column",
        "unit": None,
        "role": "covariate",
    }


def copy_world(tmp_path):
    frame = world.make_frame()
    code = (frame["RemoteWork"] == "Remote").astype(float)
    frame["RemoteCode"] = code
    frame["RemoteLoose"] = (code + np.random.default_rng(4).normal(0, 0.5, len(frame))).round(3)
    snapshot = world.snapshot_dict()
    snapshot["dictionary"] += [_column("RemoteCode"), _column("RemoteLoose")]
    snapshot["timeline"] = world.confirmed_timeline(
        {"RemoteCode": "before", "RemoteLoose": "before"}
    )
    return world.world(tmp_path, frame=frame, snapshot=snapshot)


def test_a_copy_of_the_exposure_is_found_and_a_related_column_is_not(tmp_path):
    ctx, ws = copy_world(tmp_path)
    assert adjustment.exposure_copies_of(ws, ["RemoteWork"]) == {"RemoteCode"}
    # positive control: the same columns are no copy of the other exposure
    assert adjustment.exposure_copies_of(ws, ["AISelect"]) == set()
    for job in ctx.copies:
        for call in job.table.calls:
            assert call.op == "collinearity" and call.args["rows"]["parts"] == ["reserve"]
            assert not any(outcome in json.dumps(call.args) for outcome in OUTCOMES)


def test_no_adjustment_set_holds_the_copy(tmp_path):
    _, ws = copy_world(tmp_path)
    default = covariates.default_of(ws, "H1")
    assert "RemoteCode" not in default and "RemoteLoose" in default
    assert "copy of the exposure" in barred_reason(ws, "H1", "RemoteCode", "JobSat")
    assert barred_reason(ws, "H1", "RemoteLoose", "JobSat") is None
    program = {"exposure": ["RemoteWork"], "outcome": ["JobSat"], "covariates": default}
    wide = adjustment.wide_set(ws, program)
    assert "RemoteCode" not in wide and "RemoteLoose" in wide


def test_the_wide_comparison_says_which_column_it_left_out_and_why(tmp_path):
    ctx, ws = copy_world(tmp_path)
    world.fill(ctx, ws, until="lock")
    (wide,) = [f for f in adjustment.comparison_forks(ws, "H1") if f["name"] == "wide_adjustment"]
    assert "RemoteCode" not in wide["program"].covariates
    assert "Left out: RemoteCode, because the exposure is a linear function" in wide["change"]


def test_the_plan_names_the_columns_the_copy_check_could_not_check(tmp_path):
    frame = world.make_frame()
    frame["Town"] = [f"town {i % 60}" for i in range(len(frame))]
    snapshot = world.snapshot_dict()
    snapshot["dictionary"].append({**_column("Town"), "type": "string", "measure": "nominal"})
    snapshot["timeline"] = world.confirmed_timeline({"Town": "before"})
    ctx, ws = world.world(tmp_path, frame=frame, snapshot=snapshot)
    assert adjustment.mapping(ws, adjustment.EXPOSURE_COPIES)["RemoteWork"]["unchecked"] == {
        "Town": "many_levels"
    }
    world.fill(ctx, ws, until="lock")
    notes = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")["covariate_notes"]
    (note,) = [n for n in notes if "could not check" in n]
    assert "copy of RemoteWork" in note and "Town (more than 30 levels)" in note


def test_without_a_copy_the_wide_comparison_says_nothing_left_out(tmp_path):
    # control: the plain table has no copy, and the change keeps its words
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    (wide,) = [f for f in adjustment.comparison_forks(ws, "H1") if f["name"] == "wide_adjustment"]
    assert "Left out" not in wide["change"]
    notes = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")["covariate_notes"]
    assert not any("could not check" in n for n in notes)
