"""The snapshot carries one fitness entry per pair of the question map."""

from __future__ import annotations

from logos_contract.handoff import content_hash
from logos_tables.firewall import WITHHELD

from logos_dataset import handoff, screen
from logos_dataset.workspace import limits_of, put
from tests.support import as_researcher, mapped, prepared, with_row


def test_the_snapshot_has_the_pair_of_the_question_map_with_its_complete_rows(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    counted = ws.get("pair_complete")
    assert [p[:2] for p in counted["pairs"]] == [["RemoteWork", "JobSat"]]
    assert 0 < counted["pairs"][0][2] <= counted["rows"]
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert (pair.exposure, pair.outcome) == ("RemoteWork", "JobSat")
    assert pair.sample_strength.status != "unknown" and pair.missing.status != "unknown"


def test_the_rows_per_level_come_from_the_table_and_hide_a_rare_level(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    counted = ws.get("pair_complete")["level_counts"]
    assert set(counted) >= {"RemoteWork"} and sum(n or 0 for n in counted["RemoteWork"]) > 0
    min_cell = limits_of(ws).min_cell
    assert all(n is None or n >= min_cell for levels in counted.values() for n in levels)


def test_with_no_timeline_the_snapshot_never_states_a_causal_ceiling(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert pair.timing.status == "unknown" and pair.claim_ceiling != "causal"


def test_the_snapshot_reads_the_skipped_checks_of_the_workspace_and_none_means_not_run(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    put(ws, "skipped_checks", None)  # the prelude screened the table; None is a screening not run
    assert "has not run" in handoff.build_snapshot(ws).pair_fitness[0].cluster.reason
    put(ws, "skipped_checks", [])
    assert "has not run" not in handoff.build_snapshot(ws).pair_fitness[0].cluster.reason
    skipped = {"check_id": "cluster_icc", "columns": [], "reason": "check_failed"}
    put(ws, "skipped_checks", [skipped])
    cluster = handoff.build_snapshot(ws).pair_fitness[0].cluster
    assert cluster.status != "ok" and "check_failed" in cluster.reason


def test_a_screening_that_could_not_run_leaves_the_pair_unknown_and_one_that_ran_does_not(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    screen.record(ws, {"screening": {"findings": [], "not_applicable": []}})
    ran = handoff.build_snapshot(ws).pair_fitness[0]
    assert "has not run" not in ran.positivity.reason + ran.cluster.reason
    screen.record(ws, {"error": WITHHELD})
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert pair.positivity.status == "unknown" and pair.cluster.status == "unknown"
    assert WITHHELD in pair.positivity.reason and pair.claim_ceiling != "causal"
    assert "could not run" in pair.positivity.reason and "has not run" not in pair.positivity.reason


def test_a_workspace_with_no_screening_recorded_still_reads_as_not_run(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    put(ws, "skipped_checks", None)
    assert screen.skipped_for_pairs(ws) is None
    screen.record(ws, {"error": WITHHELD})
    # positive control: the whole-screening entry reaches the pair with its reason
    assert screen.skipped_for_pairs(ws)[0]["reason"] == WITHHELD


def test_no_order_in_the_workspace_settles_the_timing_of_the_pair(tmp_path):
    """The time order is asked after the hypotheses, so this stage never publishes one."""
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    with_row(ws, "RemoteWork", time_axis="before", time_claim={"source": "researcher"})
    with_row(ws, "JobSat", time_axis="after", time_claim={"source": "researcher"})
    snapshot = handoff.build_snapshot(ws)
    assert snapshot.pair_fitness[0].timing.status == "unknown"
    assert snapshot.pair_fitness[0].claim_ceiling != "causal"


def test_a_map_no_researcher_approved_limits_the_measurement_of_the_pair(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    put(ws, "findings", [])
    measurement = handoff.build_snapshot(ws).pair_fitness[0].measurement
    assert measurement.status == "limited" and "researcher" in measurement.reason


def test_a_finding_in_the_workspace_reaches_the_pair_and_changes_the_hash(tmp_path):
    ctx, ws = prepared(tmp_path)
    with as_researcher():
        mapped(ctx, ws)
    put(ws, "findings", [])  # the prelude screened the table; start from no finding at all
    before = handoff.build_snapshot(ws)
    assert before.pair_fitness[0].measurement.status == "ok"
    found = {
        "id": "floor_ceiling:JobSat",
        "check_id": "floor_ceiling",
        "category": "plausibility",
        "columns": ["JobSat"],
    }
    put(ws, "findings", [found])
    after = handoff.build_snapshot(ws)
    assert after.pair_fitness[0].measurement.status == "limited"
    assert content_hash(after) != content_hash(before)


def test_a_closely_linked_exposure_of_unconfirmed_order_says_so_in_the_timing_of_its_pair(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    put(ws, "findings", [])
    plain = handoff.build_snapshot(ws).pair_fitness[0].timing
    assert "recorded after" not in plain.reason
    found = {
        "id": "order_unconfirmed:JobSat:RemoteWork",
        "check_id": "order_unconfirmed",
        "category": "plausibility",
        "columns": ["JobSat", "RemoteWork"],
    }
    put(ws, "findings", [found])
    timing = handoff.build_snapshot(ws).pair_fitness[0].timing
    assert timing.status == "unknown" and "may have been recorded after" in timing.reason
    unrelated = {**found, "columns": ["JobSat", "Other"]}
    put(ws, "findings", [unrelated])
    assert "recorded after" not in handoff.build_snapshot(ws).pair_fitness[0].timing.reason
