"""An amendment the researcher approves before the unseal: code computes the confirmatory analysis
again under the amended plan and seals it as a second result in the envelope, beside the first,
which stays final. Neither enters the workspace before the unseal; after it the amended result is
the primary one and the locked plan's result is reported as a sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pytest

from logos_execution import handoff, investigation, programs
from logos_execution.data.tables import part_rows
from logos_execution.report.assessment import execution_status
from logos_execution.workspace import put
from tests.support import world

ESTIMATE_KEYS = {"value", "ci_low", "ci_high", "p_value", "estimate", "coefficient"}


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("amendment"))


def amend(ctx, ws, change="drop_covariate", column="age"):
    world.call(ctx, ws, "investigate", hypothesis_id="H1", check="positivity")
    world.call(
        ctx,
        ws,
        "record_finding",
        hypothesis_id="H1",
        check_id="C1",
        refers_to="positivity",
        observation="The arms overlap poorly in age.",
    )
    return world.call(
        ctx,
        ws,
        "propose_amendment",
        finding_id="F1",
        change=change,
        column=column,
        reason="Age does not belong in the adjustment.",
    )


def confirmation(w):
    frame = w.frame[part_rows(w.labels, "confirmation")]
    return frame.dropna(subset=["group", "y", "age"])


def test_an_approved_amendment_seals_a_second_result_with_its_own_receipt(w):
    ctx, ws = world.prepared(w)
    amended = amend(ctx, ws)
    assert amended["class"] == investigation.AMENDMENT
    envelope = ws.get("envelope")
    for entry_id in ("H1-main", "H1-main-amended"):
        assert envelope[entry_id]["result_sha256"] == ctx.platform.entries[entry_id].result_sha256
        assert ctx.platform.entries[entry_id].kind == "confirmatory"
    first = ctx.platform.entries["H1-main"].result
    second = ctx.platform.entries["H1-main-amended"].result
    assert second["amendment"]["label"] == investigation.BEFORE_UNSEAL
    assert second["amendment"]["program"]["covariates"] == []
    # computed again under the amended plan: with no covariate the estimate is the gap of the means
    rows = confirmation(w)
    means = rows.groupby("group")["y"].mean()
    assert second["estimate"]["value"] == pytest.approx(means["b"] - means["a"], abs=1e-6)
    assert first["estimate"]["value"] != pytest.approx(second["estimate"]["value"], abs=1e-6)
    # positive control of the matcher: the posted result holds an estimate
    assert set(world.keys(second)) & ESTIMATE_KEYS
    # no object of the workspace and nothing the tool answered holds one
    for name in set(ws.names()) - {"plan"}:
        found = set(world.keys(ws.get(name)))
        assert not found & ESTIMATE_KEYS, (name, found & ESTIMATE_KEYS)
    assert not set(world.keys(amended)) & ESTIMATE_KEYS


def test_trimming_to_the_overlap_keeps_the_rows_inside_every_arm_s_range(w):
    ctx, ws = world.prepared(w)
    amend(ctx, ws, change="trim_to_overlap", column="age")
    second = ctx.platform.entries["H1-main-amended"].result
    rows = confirmation(w)
    ranges = rows.groupby("group")["age"].agg(["min", "max"])
    low, high = float(ranges["min"].max()), float(ranges["max"].min())
    (kept,) = second["amendment"]["program"]["population"]
    assert kept == {"variable": "age", "levels": [], "min": low, "max": high}
    inside = int(np.sum((rows["age"] >= low) & (rows["age"] <= high)))
    assert second["n_used"] == inside < len(rows)


def test_after_the_unseal_the_amended_result_leads_and_the_locked_one_is_a_sensitivity(w):
    ctx, ws = world.prepared(w)
    amend(ctx, ws)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    first = ctx.platform.entries["H1-main"].result
    second = ctx.platform.entries["H1-main-amended"].result
    results = handoff.all_results(ws)
    assert results["H1-main"]["estimate"] == second["estimate"]
    assert "H1-main-amended" not in results
    verdict = next(v for v in ws.get("verdicts") if v["experiment_id"] == "H1-main")
    assert verdict["amendment"]["label"] == investigation.BEFORE_UNSEAL
    locked = verdict["locked_plan"]
    assert locked["role"] == "sensitivity"
    assert locked["estimate"] == first["estimate"]
    verdicts = {"supported", "contradicted", "inconclusive", "trivial", "equivalent"}
    assert locked["verdict"] in verdicts
    # the amended program is a deviation code made, in the run status of its result layers
    status = execution_status("H1-main", results["H1-main"], ws.get("deviations"), [])
    assert status["state"] == "deviated" and "drop_covariate of age" in status["reason"]
    # both posted results are computed again and match their receipts
    replicated = {e["entry_id"]: e["equal"] for e in ws.get("replicator")["entries"]}
    assert replicated["H1-main"] and replicated["H1-main-amended"]
    text = handoff.build_results_md(ws)
    assert "Amended before the unseal" in text
    assert "H1-main (locked plan, sensitivity)" in text


@pytest.mark.parametrize(
    ("change", "column", "reason"),
    [
        ("drop_covariate", "site", "not a covariate of"),
        ("trim_to_overlap", "group", "not a covariate of"),
    ],
)
def test_an_amendment_the_main_program_cannot_take_is_refused(w, change, column, reason):
    ctx, ws = world.prepared(w)
    refused = amend(ctx, ws, change, column)
    assert reason in refused["error"]
    assert "H1-main-amended" not in ctx.platform.entries
    assert investigation.report(ws)["findings"][0]["class"] == investigation.LIMITATION


def test_a_hypothesis_is_amended_once(w):
    ctx, ws = world.prepared(w)
    amend(ctx, ws)
    world.call(
        ctx,
        ws,
        "record_finding",
        hypothesis_id="H1",
        check_id="C1",
        refers_to="positivity",
        observation="The arms overlap poorly.",
    )
    again = world.call(
        ctx,
        ws,
        "propose_amendment",
        finding_id="F2",
        change="trim_to_overlap",
        column="age",
        reason="Trim as well.",
    )
    assert "amended already" in again["error"]


def test_an_amendment_that_does_not_compute_is_a_gap_and_the_locked_result_leads(w, monkeypatch):
    ctx, ws = world.prepared(w)

    def no_estimate(program, *_args, **_kwargs):
        return {
            "experiment_id": program.experiment_id,
            "hypothesis_id": program.hypothesis_ids[0],
            "kind": "main",
            "estimate": None,
            "not_computed": "separation",
            "seconds": 0.0,
        }

    with monkeypatch.context() as patched:
        patched.setattr(programs, "program_result", no_estimate)
        amended = amend(ctx, ws)
    assert "H1-main-amended" not in ctx.platform.entries
    assert "H1-main-amended" not in programs.receipts(ws)
    assert "result_sha256" not in amended["change_record"]
    (gap,) = [g for g in investigation.gaps(ws) if "was not sealed" in g]
    assert "separation" in gap
    assert world.call(ctx, ws, "request_unseal")["ok"]
    first = ctx.platform.entries["H1-main"].result
    assert handoff.all_results(ws)["H1-main"]["estimate"] == first["estimate"]
    verdict = next(v for v in ws.get("verdicts") if v["experiment_id"] == "H1-main")
    assert "amendment" not in verdict and "locked_plan" not in verdict


def test_a_released_amended_result_without_an_estimate_never_replaces_the_locked_one(w):
    ctx, ws = world.prepared(w)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    first = ctx.platform.entries["H1-main"].result
    hollow = {**first, "estimate": None, "not_computed": "separation", "amendment": {}}
    put(ws, "results", {**ws.get("results"), "H1-main-amended": hollow})
    found = handoff.all_results(ws)
    assert found["H1-main"]["estimate"] == first["estimate"]
    assert "H1-main-amended" not in found
