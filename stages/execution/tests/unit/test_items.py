"""Each contract item is a check on the workspace: green on the untouched world, red with a reason
that names the program and the tool that repairs it."""

import pytest
from logos_engine.harness.loop import peek

from logos_execution import items
from logos_execution.tools import exploration as exploration_tools
from logos_execution.workspace import log_event, mapping, put
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("items"))


def states(ws):
    return {row["key"]: row for row in peek(items.CONTRACT, ws)}


def test_the_contract_has_thirteen_items_in_order():
    assert [i.key for i in items.CONTRACT] == [
        "lock",
        "rehearsal",
        "dry_run",
        "confirmatory",
        "robustness",
        "unseal",
        "verdicts",
        "replication",
        "exploration",
        "packaging",
        "replicator",
        "interpretation",
        "claim_acceptance",
    ]


def test_after_the_prelude_only_the_unsealed_items_are_red(w):
    _, ws = world.prepared(w)
    found = states(ws)
    assert [k for k, r in found.items() if r["state"] == "green"] == [
        "lock",
        "rehearsal",
        "dry_run",
        "confirmatory",
        "robustness",
    ]
    assert found["unseal"]["reason"] == "the results are sealed; call request_unseal"
    assert found["packaging"]["reason"] == "the results are sealed"


def test_a_tampered_plan_ends_the_run_so_no_item_asks_for_a_repair(w):
    _, ws = world.prepared(world.tampered(w))
    assert "hashes to" in items.check_lock(ws).reason
    assert items.check_confirmatory(ws).reason.startswith("H1-main has no receipt")
    assert {row["state"] for row in states(ws).values()} == {"not_applicable"}


def test_a_rehearsal_that_differs_names_the_hypothesis(w):
    _, ws = world.prepared(w)
    entries = ws.get("rehearsal")
    put(
        ws,
        "rehearsal",
        [{**entries[0], "golden_equal": False, "problem": "the golden differs"}, entries[1]],
    )
    assert items.check_rehearsal(ws).reason == "H1: the golden differs"


def test_a_missing_dry_run_is_red_and_a_negative_control_not_derived_is_a_fact(w):
    _, ws = world.prepared(w)
    runs = mapping(ws, "dry_runs")
    put(ws, "dry_runs", {k: v for k, v in runs.items() if k != "H2-fork-1"})
    assert items.check_dry_run(ws).reason == "no dry run of H2-fork-1"
    put(ws, "dry_runs", {**runs, "H1-negative-control": {"not_derived": "no column"}})
    assert items.check_dry_run(ws).ok


def test_an_error_entry_is_red_and_names_rerun_program(w):
    _, ws = world.prepared(w)
    envelope = mapping(ws, "envelope")
    put(ws, "envelope", {**envelope, "H1-main": {"error": "the computation raised ValueError"}})
    assert items.check_confirmatory(ws).reason == (
        "H1-main failed: the computation raised ValueError; call rerun_program"
    )
    assert items.check_robustness(ws).ok


def test_a_negative_control_that_was_not_derived_satisfies_the_robustness_item(w):
    _, ws = world.prepared(w)
    envelope = mapping(ws, "envelope")
    put(ws, "envelope", {**envelope, "H1-negative-control": {"not_derived": "no column"}})
    assert items.check_robustness(ws).ok
    del envelope["H1-negative-control"]
    put(ws, "envelope", envelope)
    assert "H1-negative-control has no receipt" in items.check_robustness(ws).reason


def test_after_the_unseal_the_items_wait_for_the_exploration(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    found = states(ws)
    # the interpretation and the claim acceptance are red too, but they wait for the exploration
    # and get no task before it
    assert [k for k, r in found.items() if r["state"] == "red"] == [
        "exploration",
        "interpretation",
        "claim_acceptance",
    ]
    assert "at least 1 are needed; call explore" in found["exploration"]["reason"]


def test_a_surprise_without_a_decision_and_a_candidate_without_a_tier_are_red(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert (
        "passed their noise bar and have no candidate or reason"
        in items.check_exploration(ws).reason
    )
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    assert (
        "candidates C1 have no tier; call confirm_candidates" in items.check_exploration(ws).reason
    )
    world.call(ctx, ws, "confirm_candidates")
    assert "hypotheses H2 have no procedure yet" in items.check_exploration(ws).reason
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    assert items.check_exploration(ws).ok and items.check_packaging(ws).ok


def test_the_streak_ends_the_exploration_only_once_every_hypothesis_has_a_scan(w, monkeypatch):
    # the synthetic table has one modifier, and this test needs several procedures
    monkeypatch.setattr(exploration_tools, "_same_scan", lambda *_: None)
    ctx, ws = world.prepared(w, settings={"explore_min_procedures": 5, "explore_noise_streak": 1})
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    reason = items.check_exploration(ws).reason
    assert "hypotheses H1 have no procedure yet; call explore" in reason
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=1, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    assert items.check_exploration(ws).ok


def test_a_validation_without_result_or_reason_is_red(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    put(ws, "replication", {})
    assert (
        items.check_replication(ws).reason
        == "H1 has neither a validation result nor a recorded reason"
    )
    put(ws, "replication", {"H1": {"reason": "the file was not sent"}})
    assert items.check_replication(ws).ok


def test_a_validation_file_that_was_not_sent_is_a_recorded_reason(w):
    ctx, ws = world.prepared(w, with_validation=False)
    world.call(ctx, ws, "request_unseal")
    assert "was not sent" in ws.get("replication")["H1"]["reason"]
    assert items.check_replication(ws).ok


def test_a_rerun_that_differs_is_red_and_names_the_entry(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    report = ws.get("replicator")
    entries = [{**report["entries"][0], "equal": False}, *report["entries"][1:]]
    put(ws, "replicator", {"entries": entries, "all_equal": False})
    assert (
        items.check_replicator(ws).reason
        == f"the rerun differs from the envelope for {entries[0]['entry_id']}"
    )


def test_the_verdicts_item_names_a_hypothesis_without_a_verdict(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    put(ws, "verdicts", [v for v in ws.get("verdicts") if v["hypothesis_id"] != "H2"])
    assert items.check_verdicts(ws).reason == "H2 has no verdict"


def test_the_replication_item_does_not_apply_without_an_external_validation(w):
    import copy

    plan = copy.deepcopy(w.plan)
    plan["external_validation"] = None
    _, ws = world.prepared(world.tampered(w))
    put(ws, "plan", plan)
    assert items.check_replication(ws).not_applicable


def test_log_event_keeps_the_order(w):
    _, ws = world.prepared(w)
    log_event(ws, {"kind": "x"})
    assert ws.get("envelope_log")[-1] == {"kind": "x"}


def test_the_exploration_item_does_not_apply_when_no_main_program_can_be_scanned(w):
    _, ws = world.prepared(w)
    plan = ws.get("plan")
    for hypothesis in plan["hypotheses"]:
        hypothesis["program"]["family"] = "logistic_regression"
    put(ws, "plan", plan)
    found = items.check_exploration(ws)
    assert found.ok and found.not_applicable
    assert "linear_regression" in found.reason and "mean_difference" in found.reason
