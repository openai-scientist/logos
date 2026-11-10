"""The redesign tool: one changed design of a main program, tested on the reserve rows only."""

from datetime import UTC, datetime

import pytest
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_tables.split import RESERVE

from logos_execution import handoff
from logos_execution.report import result_package
from logos_execution.report.result_package import _Missing
from logos_execution.tools.common import SEALED
from logos_execution.workspace import held, limits_of, lock_of, mapping, plan_of, snapshot_of
from tests.support import world


@pytest.fixture
def unsealed_world(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def _redesign(ctx, ws, **args):
    return world.call(
        ctx, ws, "redesign", **{"hypothesis_id": "H1", "reason": "H1 without covariates"} | args
    )


def test_a_redesign_waits_for_the_unseal(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    assert _redesign(ctx, ws, covariates=[]) == {"error": SEALED}


def test_a_redesign_runs_on_the_reserve_rows_only_and_is_a_candidate(unsealed_world):
    ctx, ws = unsealed_world
    done = _redesign(ctx, ws, covariates=[])
    assert done["ok"] and done["label"].startswith("redesign")
    assert done["confirmation"]["part"] == "reserve"
    reserve_rows = int((held(ctx, ws).labels == RESERVE).sum())
    assert 0 < done["confirmation"]["test"]["n"] <= reserve_rows
    assert done["tier"] in ("reserve", None)
    assert [e["id"] for e in mapping(ws, "candidates").get("cards", [])] == []
    assert [e["id"] for e in ws.get("redesigns")] == ["R1"]


def test_a_second_redesign_is_refused_at_the_cap(unsealed_world):
    ctx, ws = unsealed_world
    assert limits_of(ws).redesigns_on_reserve == 1
    assert _redesign(ctx, ws, covariates=[])["ok"]
    refused = _redesign(ctx, ws, covariates=["age"])
    assert "the settings allow 1 redesign" in refused["error"]
    assert len(ws.get("redesigns")) == 1


def test_a_cap_of_zero_refuses_every_redesign(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path), settings={"redesigns_on_reserve": 0})
    world.call(ctx, ws, "request_unseal")
    assert "the settings allow 0 redesign" in _redesign(ctx, ws, covariates=[])["error"]


def test_without_reserve_rows_a_redesign_is_refused(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path, reserve=0))
    world.call(ctx, ws, "request_unseal")
    assert "no reserve rows" in _redesign(ctx, ws, covariates=[])["error"]
    assert not ws.get("redesigns")


def test_a_redesign_that_changes_nothing_or_holds_a_number_is_refused(unsealed_world):
    ctx, ws = unsealed_world
    assert "changes nothing" in _redesign(ctx, ws)["error"]
    assert (
        "numbers come from code"
        in _redesign(ctx, ws, reason="a 20 percent drop", covariates=[])["error"]
    )
    assert not ws.get("redesigns")


def test_the_redesign_is_published_as_a_candidate_with_the_e_bonferroni_of_its_family(
    unsealed_world,
):
    ctx, ws = unsealed_world
    done = _redesign(ctx, ws, covariates=[])
    test = done["confirmation"]["test"]
    assert test["computed"]
    bundle = handoff.build_bundle(ws)
    records = {
        r.analysis_id: r for r in EvidenceRecords.model_validate(handoff.build_records(ws)).records
    }
    record = records["R1"]
    assert record.confirmatory is False and record.role == "exploratory"
    split = lock_of(ws).split_digest
    assert record.evidence_rows == f"reserve:{handoff.primary_digest(snapshot_of(ws))}:{split}"
    family = limits_of(ws).explore_max_candidates + limits_of(ws).redesigns_on_reserve
    assert record.e_value == pytest.approx(0.5 * test["p_one_sided"] ** -0.5 / family)
    assert records["H1-main"].confirmatory is True
    assert done["tier"] == "reserve"  # the world's effect is strong
    (candidate,) = bundle.candidates
    assert candidate.confirmation_tier.value == "reserve"
    assert candidate.details["card"]["kind"] == "redesign"
    assert "R1: group|y|>0" in handoff.build_results_md(ws)
    added = result_package._added_analyses(
        bundle, plan_of(ws), snapshot_of(ws), datetime.now(UTC), _Missing()
    )
    assert added[0]["comparison"].startswith("the main comparison") and "interaction" not in str(
        added
    )
    assert handoff.seeds_of(ws)["redesign"] == {"H1-main-redesign-1": done["confirmation"]["seed"]}
