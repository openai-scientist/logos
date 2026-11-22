"""A release names the outcome and exposure of the plan, so the data host refuses, before unseal,
a call that reads the outcome with another column, on both ways a table is answered."""

import pytest
from logos_contract import JobResult
from logos_contract.handoff import content_hash
from logos_engine import StepError
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL

from logos_experiment_design import covariates, plan, releases
from tests.support import world

REFUSED = {"error": REFUSED_BEFORE_UNSEAL}
PROGRAM = {"outcome": ["JobSat"], "exposure": ["RemoteWork"], "covariates": ["WorkExp"]}


def _run(tmp_path, platform):
    if platform:
        return world.world(tmp_path, platform_frame=world.make_frame())
    return world.world(tmp_path)


@pytest.mark.parametrize("platform", [False, True])
def test_a_call_reading_the_outcome_with_the_exposure_is_refused_before_unseal(tmp_path, platform):
    ctx, ws = _run(tmp_path, platform)
    reads_outcome = covariates.screen_args(ws, "RemoteWork", ["JobSat"])
    reads_other = covariates.screen_args(ws, "RemoteWork", ["WorkExp"])
    _, found = releases.ask(ctx, ws, [reads_outcome, reads_other], op=covariates.SCREEN)
    assert found[0] == REFUSED
    assert found[1] != REFUSED and "error" not in found[1]  # positive control
    if not platform:
        sent = [r.table for r in ctx.sent]
        assert all(t.unsealed is False for t in sent)
        assert {t.outcome for t in sent} >= {"JobSat", "ConvertedCompYearly"}
        assert all(t.exposure for t in sent)


@pytest.mark.parametrize("platform", [False, True])
def test_the_calls_a_release_makes_before_unseal_are_not_refused(tmp_path, platform):
    ctx, ws = _run(tmp_path, platform)
    filtered = {
        **PROGRAM,
        "population": [{"variable": "Country", "levels": ["US"], "min": None, "max": None}],
    }
    calls = {
        "relations": [releases.relations_args(ws, filtered), releases.spread_args(ws, "JobSat")],
        "unit_icc": [releases.unit_icc_args(ws, "JobSat", "Country")],
    }
    for op, args in calls.items():
        _, found = releases.ask(ctx, ws, args, op=op)
        assert REFUSED not in found, op
    _, found = releases.ask(ctx, ws, [releases.levels_args(ws, "JobSat")])
    assert REFUSED not in found
    screen = covariates.screen_args(ws, "RemoteWork", ["WorkExp"])
    assert REFUSED not in releases.ask(ctx, ws, [screen], op=covariates.SCREEN)[1]


def test_local_node_without_a_design_release_capability_explains_the_runtime_update(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"].update(storage="local", runner_capabilities={"families": []})
    ctx.sent.clear()
    with pytest.raises(StepError) as raised:
        releases.ask(ctx, ws, [releases.spread_args(ws, "JobSat")])
    assert raised.value.code == "LOCAL_NODE_CAPABILITY"
    assert "protected runtime" in str(raised.value)
    assert ctx.sent == []


def test_local_node_uses_the_same_pre_unseal_refusal_without_posting_an_outcome_relation(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"]["storage"] = "local"
    ctx.sent.clear()
    args = releases.relations_args(ws, PROGRAM)
    _, found = releases.ask(ctx, ws, [{**args, "related": ["JobSat", "RemoteWork"]}])
    assert found == [{"error": REFUSED_BEFORE_UNSEAL}]
    assert ctx.sent == []


@pytest.mark.parametrize("reason", ["unsupported", "disclosure"])
def test_local_node_refusal_leaves_no_logged_release(tmp_path, reason):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"]["storage"] = "local"
    ctx.sent.clear()
    before = list(releases.release_log(ws))

    ctx.jobs = lambda _: JobResult(status="not_computed", runner_version="test", error=reason)
    assert releases.release_missing(ctx, ws, [releases.spread_args(ws, "JobSat")])
    assert len(ctx.sent) == 1
    assert releases.release_log(ws) == before


def test_local_node_jobs_survive_plan_projection_and_are_hashed(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"]["storage"] = "local"
    ctx.sent.clear()
    args = [releases.spread_args(ws, "JobSat"), releases.levels_args(ws, "RemoteWork")]
    assert releases.release_missing(ctx, ws, args) is None
    planned = plan.assemble(ws)
    marks = planned.design_diagnosis["releases"]
    assert [mark["node_job_id"] for mark in marks] == [
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
    ]
    after_json = type(planned).model_validate_json(planned.model_dump_json())
    assert content_hash(after_json) == content_hash(planned)
    after_json.design_diagnosis["releases"][0]["node_job_id"] = marks[1]["node_job_id"]
    assert content_hash(after_json) != content_hash(planned)
