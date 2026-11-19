"""An amendment the researcher approves before the unseal: code computes the confirmatory analysis
again under the amended plan and seals it as a second result in the envelope, beside the first,
which stays final. Neither enters the workspace before the unseal; after it the amended result is
the primary one and the locked plan's result is reported as a sensitivity analysis."""

from __future__ import annotations

import pytest

from logos_execution import handoff, investigation, programs
from logos_execution.data.tables import part_rows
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
