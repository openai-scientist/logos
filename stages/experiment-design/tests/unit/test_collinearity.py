"""Code computes the variance inflation factor of the default covariates and the exposure of each
hypothesis before the agent starts, without reading an outcome. A factor above the limit raises a
signal and enters the plan; nothing is dropped.

The table of ``world.make_frame`` is the reference: its covariates are drawn from the exposure and
not from each other, so none is a near copy. A near copy of experience joins the dictionary in the
tests that need one."""

import json

import numpy as np
from logos_contract import JobResult
from logos_engine.harness import signals_of

from logos_experiment_design import collinearity, covariates
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from tests.support import world

OUTCOMES = {"JobSat", "ConvertedCompYearly"}


def copy_world(tmp_path, **options):
    """A world where ``ExpCopy`` is experience plus a little noise, so it is related to the
    exposure and enters the default beside experience."""
    frame = world.make_frame()
    noise = np.random.default_rng(3).normal(0, 0.2, len(frame))
    frame["ExpCopy"] = (frame["WorkExp"] + noise).round(2)
    snapshot = world.snapshot_dict()
    snapshot["dictionary"].append(
        {
            "column": "ExpCopy",
            "type": "numeric",
            "measure": "scale",
            "meaning": "a column",
            "unit": None,
            "role": "covariate",
            "time_axis": "before",
            "source_marks": {"meaning": "model"},
        }
    )
    return world.world(tmp_path, frame=frame, snapshot=snapshot, **options)


def test_two_near_copy_covariates_raise_the_signal_and_enter_the_plan(tmp_path):
    ctx, ws = copy_world(tmp_path)
    assert {"WorkExp", "ExpCopy"} <= set(covariates.default_of(ws, "H1"))
    (signal, *_) = [s for s in signals_of(ws) if s.refs.hypotheses == ["H1"]]
    assert signal.kind.value == "collinear_covariates" and signal.info_tier.value == "I1"
    assert signal.refs.columns == ["WorkExp", "ExpCopy"] and signal.status.value == "open"
    item = assemble(ws).hypotheses[0]
    assert set(item["collinearity"]["vif"]) == {"WorkExp", "ExpCopy"}
    assert all(v > item["collinearity"]["limit"] for v in item["collinearity"]["vif"].values())
    limit = item["collinearity"]["limit"]
    assert f"Limitation: the variance inflation factor of these columns is above {limit:g}" in (
        render_sap(assemble(ws))
    )
    # nothing is dropped: the default still holds both
    assert {"WorkExp", "ExpCopy"} <= set(next(h for h in ws.get("hypotheses"))["covariates"])
    assert len(ctx.collinearity) == 1


def test_independent_covariates_raise_no_signal_and_the_plan_has_no_field(tmp_path):
    ctx, ws = world.world(tmp_path)
    assert covariates.default_of(ws, "H1") == world.DEFAULT_H2
    record = ws.get("collinearity")["H1"]
    assert set(record["vif"]) == {*world.DEFAULT_H2, "RemoteWork"} and record["flagged"] == []
    assert max(record["vif"].values()) < 10
    assert signals_of(ws) == []
    assert all("collinearity" not in h for h in assemble(ws).hypotheses)
    assert len(ctx.collinearity) == 1  # the job ran: the empty result is not an unrun check


def test_the_limit_is_the_setting(tmp_path):
    _, ws = copy_world(tmp_path, settings={"collinearity_vif": 100000})
    assert signals_of(ws) == []


def test_the_data_host_is_asked_for_the_exposure_and_the_covariates_only(tmp_path):
    ctx, _ = copy_world(tmp_path)
    (job,) = ctx.collinearity
    for item in job.table.calls:
        assert item.op == "collinearity" and item.args["rows"]["parts"] == ["reserve"]
        text = json.dumps(item.args)
        assert item.args["exposure"]["name"] in text  # the matcher finds a name that is there
        assert not any(outcome in text for outcome in OUTCOMES)


def test_a_check_that_cannot_run_leaves_a_line_in_the_plan_and_no_signal(tmp_path):
    host = world.host(world.make_frame())

    def jobs(request):
        if request.table.calls[0].op == "collinearity":
            return JobResult(status="failed_technical", error="boom", runner_version="t")
        return host(request)

    _, ws = world.world(tmp_path, jobs=jobs)
    assert signals_of(ws) == []
    assert "could not check" in " ".join(
        collinearity.plan_lines({"collinearity": collinearity.plan_entry(ws, "H1")})
    )
    assert "failed" in assemble(ws).hypotheses[0]["collinearity"]
