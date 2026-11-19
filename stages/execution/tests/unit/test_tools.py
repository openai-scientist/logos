"""Each tool refuses what it must, with a reason that says what to do next, and writes its object
when the call is sound."""

import pytest

from logos_execution.workspace import mapping
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("tools"))


@pytest.fixture
def sealed(w):
    return world.prepared(w)


@pytest.fixture
def unsealed(w):
    ctx, ws = world.prepared(w)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


SEALED = "results are sealed until request_unseal succeeds"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("explore", {"hypothesis_id": "H1", "modifiers": ["site"]}),
        ("propose_candidate", {"ledger_index": 0, "statement": "x"}),
        ("set_aside", {"ledger_index": 0, "reason": "x"}),
        ("confirm_candidates", {}),
        ("post_hoc", {"hypothesis_id": "H1", "reason": "x", "covariates": []}),
    ],
)
def test_the_exploration_tools_refuse_while_the_results_are_sealed(sealed, tool, args):
    ctx, ws = sealed
    assert world.call(ctx, ws, tool, **args) == {"error": SEALED}


def test_request_unseal_writes_the_unseal_the_results_and_everything_judged(unsealed):
    ctx, ws = unsealed
    assert ws.get("unseal")["approved_by"] == "user"
    assert set(ws.get("results")) == set(ctx.platform.entries)
    assert {
        v["hypothesis_id"] for v in ws.get("verdicts") if v["experiment_id"].endswith("main")
    } == {
        "H1",
        "H2",
    }
    assert set(ws.get("grades")) >= {"H1-main", "H2-main"}
    assert ws.get("evalues")["H1"]["point"] > 1 and ws.get("evalues")["H2"]["point"] > 1
    assert ws.get("replicator")["all_equal"] is True
    assert ws.get("replication")["H1"]["result"]["kind"] == "validation"
    assert [e["kind"] for e in ws.get("envelope_log")].count("unseal") == 1


def test_a_released_result_that_is_not_its_receipt_is_not_used(w):
    ctx, ws = world.prepared(w)
    entry = ctx.platform.entries["H2-main"]
    from logos_contract.envelope import result_sha256

    # the released result is not the one that was posted

    ctx.platform.entries["H2-main"] = entry.model_copy(
        update={
            "result": {**entry.result, "n_used": 1},
            "result_sha256": result_sha256({**entry.result, "n_used": 1}),
        }
    )
    assert world.call(ctx, ws, "request_unseal")["ok"]
    assert "H2-main" not in ws.get("results")
    verdict = next(v for v in ws.get("verdicts") if v["experiment_id"] == "H2-main")
    assert verdict["verdict"] == "not_computed"
    assert any("does not match the receipt" in d["why"] for d in ws.get("deviations"))


def test_a_candidate_needs_a_surprising_entry_and_numbers_from_it(unsealed):
    ctx, ws = unsealed
    assert (
        "no entry 0"
        in world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="x")["error"]
    )
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    assert (
        "stayed under its noise bar"
        in world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="x")["error"]
    )
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    refused = world.call(
        ctx, ws, "propose_candidate", ledger_index=1, statement="The effect is 42 points larger."
    )
    assert "number 42 is not taken from a computed value" in refused["error"]
    entry = ws.get("ledger")[1]
    z = f"{entry['best_cell']['z']:.2f}"
    accepted = world.call(
        ctx, ws, "propose_candidate", ledger_index=1, statement=f"Site s differs, z about {z}."
    )
    assert accepted["candidate"] == "C1"
    card = mapping(ws, "candidates")["cards"][0]
    assert (card["modifier"], card["level"], card["direction"]) == ("site", "s", "positive")
    assert card["tier"] is None and ws.get("ledger")[1]["candidate"] == "C1"
    again = world.call(ctx, ws, "propose_candidate", ledger_index=1, statement="Site s differs.")
    assert "has a candidate or a reason already" in again["error"]


def test_confirm_needs_a_candidate_and_sets_the_tier_from_the_reserve_and_the_validation(unsealed):
    ctx, ws = unsealed
    assert "no candidate waits" in world.call(ctx, ws, "confirm_candidates")["error"]
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "replicated"}}
    card = mapping(ws, "candidates")["cards"][0]
    assert card["confirmation"]["part"] == "reserve"
    assert card["confirmation"]["test"]["p_adjusted"] < 0.05
    assert ws.get("ledger")[0]["candidate_outcome"] == "tier replicated"


def test_a_deviation_or_post_hoc_reason_holds_no_number_outside_a_plan_identifier(unsealed):
    ctx, ws = unsealed
    refused = world.call(
        ctx, ws, "deviate", what="three more covariates", why="a gain of 12 percent"
    )
    assert "number 12 is not taken from a computed value" in refused["error"]
    assert "numbers come from code" in refused["error"]
    assert ws.get("deviations") == []
    assert world.call(ctx, ws, "deviate", what="H1-fork-1 uses a rank test", why="skew in H1")["ok"]
    refused = world.call(
        ctx, ws, "post_hoc", hypothesis_id="H1", reason="a 20 percent drop", covariates=[]
    )
    assert "numbers come from code" in refused["error"] and not ws.get("post_hoc")
    done = world.call(
        ctx, ws, "post_hoc", hypothesis_id="H1", reason="H1 without covariates", covariates=[]
    )
    assert done["label"] == "post hoc"
