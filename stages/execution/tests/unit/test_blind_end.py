"""A run whose plan cannot run as locked ends before the unseal and goes back to design; once the
returns are spent, or the researcher accepts the problem, the locked plan runs as it is."""

import pytest
from logos_contract.artifacts import SignalKind
from logos_contract.handoff import EvidenceBundle, NextStepKind
from logos_engine.harness import signals_of

from logos_execution import handoff, prelude
from logos_execution.data import dryrun as dryrun_module
from logos_execution.data.missingness import FLAG
from logos_execution.tools.unseal import unseal_refusal
from tests.support import world

ENDED = "ended before the unseal: "


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("blind"))


@pytest.fixture
def unbuildable(monkeypatch):
    """The dry run of H1-main reports a program that does not build."""
    real = prelude.dry_run

    def broken(program, *args, **kwargs):
        report = real(program, *args, **kwargs)
        if program.experiment_id == "H1-main":
            report["flags"]["not_computed"] = "missing_variable"
        return report

    monkeypatch.setattr(prelude, "dry_run", broken)


@pytest.fixture
def drifting(monkeypatch):
    """The dry run of H1-main finds half again as many rows as the plan counted on."""
    real = prelude.dry_run

    def drifted(program, *args, **kwargs):
        report = real(program, *args, **kwargs)
        if program.experiment_id == "H1-main":
            report["drift"] = 0.5
        return report

    monkeypatch.setattr(prelude, "dry_run", drifted)


def test_a_buildable_plan_posts_and_does_not_end_blind(w):
    ctx, ws = world.prepared(w)
    assert ws.get("blind_end") == [] and ctx.platform.entries
    assert not any(g.startswith(ENDED) for g in prelude.blind_gaps(ws))
    assert handoff.build_bundle(ws).ended_blind is False


def test_a_program_that_does_not_build_ends_the_run_with_nothing_posted(w, unbuildable):
    ctx, ws = world.prepared(w)
    assert ctx.platform.entries == {} and ws.get("envelope") == {}
    gaps = prelude.blind_gaps(ws)
    assert gaps[0].startswith(ENDED + "the program H1-main does not build")
    assert gaps[0].endswith("send the stage back to experiment_design.")
    bundle = handoff.build_bundle(ws)
    assert isinstance(bundle, EvidenceBundle)
    assert bundle.ended_blind is True and bundle.next_step is NextStepKind.revise_plan
    assert bundle.verdicts == [] and bundle.confirmatory_results == []
    assert ENDED in unseal_refusal(ws)


def test_the_bundle_of_an_early_end_still_holds_the_descriptives(w, unbuildable):
    _, ws = world.prepared(w)
    figures = handoff.build_bundle(ws).tables_and_figures
    table = next(f for f in figures if f.get("slot_id") == "table_one")
    assert table["data"]["hypotheses"]["H2"]["groups"]


def test_an_early_end_records_a_signal_of_the_branch_kind(w, unbuildable):
    _, ws = world.prepared(w)
    found = [s for s in signals_of(ws) if s.refs.object == "blind_end"]
    assert [s.kind for s in found] == [SignalKind.beyond_registered_branch]


def test_a_plan_that_differs_from_its_lock_ends_the_run(w):
    ctx, ws = world.prepared(world.tampered(w))
    assert ctx.platform.entries == {}
    assert prelude.blind_gaps(ws)[0].startswith(ENDED + "the lock check found problems")
    assert handoff.build_bundle(ws).ended_blind is True


def test_drift_only_warns_and_the_run_goes_on(w, drifting):
    ctx, ws = world.prepared(w)
    assert ws.get("drift") and ws.get("blind_end") == []
    assert ctx.platform.entries
    gaps = prelude.blind_gaps(ws)
    assert len(gaps) == 1 and gaps[0].startswith("warning before the unseal: H1-main analyses")
    assert any(s.refs.object == "drift" for s in signals_of(ws))
    assert handoff.build_bundle(ws).ended_blind is False


def test_with_the_returns_spent_the_same_plan_runs_and_the_gap_names_the_problem(w, unbuildable):
    ctx, ws = world.prepared(w, iteration=2)
    assert ws.get("blind_end") == [] and ctx.platform.entries
    gaps = prelude.blind_gaps(ws)
    assert any("the program H1-main does not build" in g and "allowed return" in g for g in gaps)
    assert handoff.build_bundle(ws).ended_blind is False


def test_one_return_is_allowed_before_the_fallback(w, unbuildable):
    _, first = world.prepared(w, iteration=1)
    _, second = world.prepared(w, iteration=2, settings={"blind_end_returns": 2})
    assert first.get("blind_end") and second.get("blind_end")


def test_an_accepted_reason_runs_the_plan_as_it_is(w, unbuildable):
    params = {prelude.ACCEPTED_REASON_PARAM: "the outcome is rare by design"}
    ctx, ws = world.prepared(w, params=params)
    assert ws.get("blind_end") == [] and ctx.platform.entries
    assert any("the outcome is rare by design" in g for g in prelude.blind_gaps(ws))


def test_a_plan_that_differs_from_its_lock_ends_the_run_even_after_the_fallback(w):
    ctx, ws = world.prepared(world.tampered(w), iteration=2)
    assert ws.get("blind_end") and ctx.platform.entries == {}


def test_the_dry_run_module_is_the_one_the_prelude_calls():
    assert prelude.dry_run is dryrun_module.dry_run


def test_differential_missingness_only_warns_and_the_run_goes_on(w, monkeypatch):
    real = prelude.dry_run

    def flagged(program, *args, **kwargs):
        report = real(program, *args, **kwargs)
        if program.experiment_id == "H2-main":
            report["missingness"] = {**(report["missingness"] or {}), "flag": FLAG, "flag_at": 0.1}
        return report

    monkeypatch.setattr(prelude, "dry_run", flagged)
    ctx, ws = world.prepared(w)
    assert ws.get("blind_end") == [] and ctx.platform.entries
    assert prelude.blind_gaps(ws) == [
        "warning before the unseal: H2-main misses cells in the exposure arms at rates that "
        "differ by at least 10%"
    ]


def test_a_locked_plan_that_cannot_be_judged_keeps_the_results_sealed(w):
    from logos_engine.harness import Actor

    from logos_execution.report.judge import unjudgeable
    from logos_execution.workspace import plan_of

    _, ws = world.prepared(w)
    plan = ws.get("plan")
    assert unjudgeable(plan_of(ws)) == [] and unseal_refusal(ws) is None
    first, *rest = plan["hypotheses"]
    bare = {**first, "decision_rule": {}, "interpretation": []}
    ws.put("plan", {**plan, "hypotheses": [bare, *rest]}, Actor.code)
    reason = unseal_refusal(ws)
    assert "cannot be judged, so the results stay sealed" in reason
    assert f"{first['id']} has no test level (alpha) and no interpretation table" in reason
