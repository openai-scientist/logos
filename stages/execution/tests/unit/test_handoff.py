"""The published files, built from a workspace that went through the whole flow."""

import pytest
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.handoff import EvidenceBundle

from logos_execution import handoff
from logos_execution.workspace import limits_of, lock_of, snapshot_of
from tests.support import world


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("handoff")))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    world.call(ctx, ws, "post_hoc", hypothesis_id="H1", reason="no covariate", covariates=[])
    return ctx, ws


def test_the_bundle_validates_and_pins_the_three_inputs(done):
    _, ws = done
    bundle = handoff.build_bundle(ws)
    EvidenceBundle.model_validate(bundle.model_dump(mode="json"))
    assert set(bundle.pinned) == {"dataset-snapshot", "analysis-plan", "analysis-lock"}
    assert [r["experiment_id"] for r in bundle.confirmatory_results] == ["H1-main", "H2-main"]
    assert set(bundle.grade) == {"H1", "H2"}
    # the bundle's step is the primary finding's, and never a kind no action follows
    (primary,) = [f for f in bundle.findings if f.hypothesis_id == "H1"]
    assert (bundle.next_step.value if bundle.next_step else None) == primary.next_step
    assert bundle.next_step not in ("write_paper", "collect_more_data", "explore_signal")


def test_the_records_validate_and_cover_mains_forks_validation_and_candidates(done):
    _, ws = done
    body = handoff.build_records(ws)
    assert body["schema"] == "evidence.records/v1"
    records = EvidenceRecords.model_validate(body)
    assert [r.analysis_id for r in records.records] == [
        "H1-main",
        "H2-main",
        "H1-fork-1",
        "H2-fork-1",
        "H1-validation",
        "C1",
        "C1-validation",
    ]
    assert {r.round for r in records.records} == {1}
    by_id = {r.analysis_id: r for r in records.records}
    assert by_id["H1-main"].confirmatory and not by_id["C1"].confirmatory
    assert by_id["C1"].e_value is not None and by_id["H1-fork-1"].e_value is None
    split = lock_of(ws).split_digest
    primary = handoff.primary_digest(snapshot_of(ws))
    assert primary and len(primary) == 64
    assert by_id["C1"].evidence_rows == f"reserve:{primary}:{split}"
    assert by_id["H1-main"].evidence_rows == f"confirmatory:{primary}:{split}"
    assert by_id["H1-fork-1"].evidence_rows == f"confirmatory:{primary}:{split}"
    (candidate,) = handoff.build_bundle(ws).candidates
    one_sided = candidate.details["card"]["confirmation"]["test"]["p_one_sided"]
    family = limits_of(ws).explore_max_candidates + limits_of(ws).redesigns_on_reserve
    assert by_id["C1"].e_value == pytest.approx(0.5 * one_sided**-0.5 / family)
    assert by_id["C1-validation"].evidence_rows == by_id["H1-validation"].evidence_rows
    assert by_id["C1-validation"].evidence_rows.startswith("validation:")


def test_a_run_that_never_unsealed_still_builds_its_files(tmp_path):
    ctx, ws = world.prepared(world.tampered(world.build(tmp_path)))
    bundle = handoff.build_bundle(ws)
    assert bundle.verdicts == [] and bundle.confirmatory_results == []
    assert bundle.replicator_report["all_equal"] is False
    assert bundle.replicator_report["ran"] is False  # nothing ran, so nothing is reproduced
    assert EvidenceRecords.model_validate(handoff.build_records(ws)).records == []
    assert isinstance(handoff.build_results_md(ws), str)


def _table_one_roles(ws, hid="H1"):
    groups = ws.get("table_one")["hypotheses"][hid]["groups"]
    return {column["role"] for group in groups for column in group["columns"]}


def test_table_one_lists_the_outcome_only_once_the_results_are_unsealed(done, tmp_path):
    _, ws = done
    assert "outcome" in _table_one_roles(ws)  # positive control: it is there after the unseal
    _, blind = world.prepared(world.tampered(world.build(tmp_path)))
    assert blind.get("table_one")["hypotheses"]["H1"]["groups"]  # the table was made
    assert "outcome" not in _table_one_roles(blind)
