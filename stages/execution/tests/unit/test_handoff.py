"""The published files, built from a workspace that went through the whole flow."""

import pytest
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.handoff import EvidenceBundle

from logos_execution import handoff
from logos_execution.workspace import limits_of, lock_of, mapping, put, snapshot_of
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
    assert bundle.next_step is not None and bundle.next_step.value == "write_paper"


def test_the_bundle_holds_the_candidates_the_ledger_the_post_hoc_and_the_envelope_log(done):
    _, ws = done
    bundle = handoff.build_bundle(ws)
    (candidate,) = bundle.candidates
    assert candidate.confirmation_tier.value == "replicated"
    assert candidate.details["card"]["modifier"] == "site"
    assert bundle.tried_ledger[0]["candidate"] == "C1"
    assert {e["kind"] for e in bundle.envelope_log} == {"post", "release", "unseal"}
    assert [e["kind"] for e in bundle.robustness if e["kind"] == "post_hoc"] == ["post_hoc"]
    assert {e["kind"] for e in bundle.robustness} >= {
        "fork",
        "validation",
        "negative_control",
        "confounding_evalue",
        "missing_data",
        "post_hoc",
    }


def test_every_figure_slot_has_data_or_a_missing_reason(done):
    _, ws = done
    slots = {f["slot_id"]: f for f in handoff.build_bundle(ws).tables_and_figures}
    assert set(slots) == {"F1", "F2", "F3", "table_one"}  # Table 1 is no plan slot
    assert slots["table_one"]["chart_key"] == "table_one"
    assert "data" in slots["F1"] and "data" in slots["F2"] and "missing" in slots["F3"]


def test_the_replication_package_records_every_seed_and_the_envelope_hashes(done):
    ctx, ws = done
    package = handoff.build_bundle(ws).replication_package
    base = package["seeds"]["base"]
    assert package["seeds"]["programs"]["H1-main"] == base
    assert package["seeds"]["programs"]["H2-fork-1"] == base + 4
    assert package["seeds"]["exploration"] == {"0": base + 1000}
    assert package["seeds"]["candidate_reserve"] == base + 2000
    assert package["seeds"]["validation"] == base + 3000
    assert package["seeds"]["post_hoc"] == {"H1-main-post-hoc-1": base + 4000}
    assert package["envelope_result_sha256"] == {
        k: v.result_sha256 for k, v in ctx.platform.entries.items()
    }
    assert set(package["file_sha256"]) == {"primary", "validation"}
    assert handoff.build_bundle(ws).replicator_report["all_equal"] is True
    assert "ran" not in handoff.build_bundle(ws).replicator_report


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


def test_a_candidate_that_failed_the_reserve_test_still_gets_a_record(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    found = mapping(ws, "candidates")
    (tiered,) = found["cards"]
    test = {**tiered["confirmation"]["test"], "p_one_sided": 0.8, "p_adjusted": 1.0}
    failed = {
        **tiered,
        "id": "C9",
        "tier": None,
        "confirmation": {**tiered["confirmation"], "test": test, "replication": None},
    }
    put(ws, "candidates", {**found, "cards": [tiered, failed]})
    records = EvidenceRecords.model_validate(handoff.build_records(ws)).records
    by_id = {r.analysis_id: r for r in records}
    assert by_id["C1"].e_value is not None and by_id["C9"].e_value is not None
    assert by_id["C9"].e_value == pytest.approx(
        0.5
        * 0.8**-0.5
        / (limits_of(ws).explore_max_candidates + limits_of(ws).redesigns_on_reserve)
    )
    assert by_id["C9"].e_value < 1 and by_id["C9"].evidence_rows == by_id["C1"].evidence_rows
    assert [c.details["experiment_id"] for c in handoff.build_bundle(ws).candidates] == ["C1"]


def test_the_results_text_is_rendered_from_the_bundle(done):
    _, ws = done
    text = handoff.build_results_md(ws)
    assert "H1" in text and "H2" in text


def test_a_run_that_never_unsealed_still_builds_its_files(tmp_path):
    ctx, ws = world.prepared(world.tampered(world.build(tmp_path)))
    bundle = handoff.build_bundle(ws)
    assert bundle.verdicts == [] and bundle.confirmatory_results == []
    assert bundle.replicator_report["all_equal"] is False
    assert bundle.replicator_report["ran"] is False  # nothing ran, so nothing is reproduced
    assert EvidenceRecords.model_validate(handoff.build_records(ws)).records == []
    assert isinstance(handoff.build_results_md(ws), str)


def test_a_candidate_says_how_its_p_was_adjusted(done):
    _, ws = done
    (candidate,) = handoff.build_bundle(ws).candidates
    assert candidate.details["adjustment"] == "bonferroni over explore_max_candidates = 5"
