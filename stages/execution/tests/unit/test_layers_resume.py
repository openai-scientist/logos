"""The run status and the claim assessment do not depend on where a run was stopped: they are read
from the workspace when the records and the bundle are built, and only a deviation code recorded
changes them; a deviation the agent wrote changes no layer."""

import pytest

from logos_execution import handoff, judging
from logos_execution.workspace import listing, put
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("layers"))


def unsealed(w):
    ctx, ws = world.prepared(w)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


def layers(ws) -> dict:
    records = handoff.build_records(ws)["records"]
    return {
        r["analysis_id"]: (r.get("execution_status"), r.get("assessment"))
        for r in records
        if r.get("execution_status")
    }


def code_rerun(ws) -> None:
    entry = {"what": "rerun of H1-main", "why": "rerun after a technical failure", "at": "t"}
    put(ws, "deviations", [*listing(ws, "deviations"), {**entry, "actor": "code"}])


def test_a_stop_and_a_resume_give_the_layers_of_a_run_without_a_stop(w):
    _, straight = unsealed(w)
    code_rerun(straight)
    ctx, stopped = unsealed(w)
    code_rerun(stopped)
    judging.finish_derivation(ctx, stopped)  # what the next start of the work step runs
    assert layers(straight) == layers(stopped)
    # the layers agree with the deviation log of the bundle
    assert layers(straight)["H1-main"][0]["state"] == "deviated"
    logged = handoff.build_bundle(straight).deviation_log
    assert any(d["what"] == "rerun of H1-main" for d in logged)


def test_the_deviate_tool_records_the_agent_and_changes_no_layer(w):
    ctx, ws = unsealed(w)
    before = layers(ws)
    found = world.call(ctx, ws, "deviate", what="result of H1-main", why="dropped by hand")
    assert found["ok"]
    assert listing(ws, "deviations")[-1]["actor"] == "agent"
    judging.finish_derivation(ctx, ws)
    assert layers(ws) == before and before["H1-main"][0]["state"] == "computed"
