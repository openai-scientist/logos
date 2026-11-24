"""The snapshot carries one fitness entry per pair of the question map."""

from __future__ import annotations

from logos_tables.firewall import WITHHELD

from logos_dataset import handoff, screen
from tests.support import mapped, prepared


def test_the_snapshot_has_the_pair_of_the_question_map_with_its_complete_rows(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    counted = ws.get("pair_complete")
    assert [p[:2] for p in counted["pairs"]] == [["RemoteWork", "JobSat"]]
    assert 0 < counted["pairs"][0][2] <= counted["rows"]
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert (pair.exposure, pair.outcome) == ("RemoteWork", "JobSat")
    assert pair.sample_strength.status != "unknown" and pair.missing.status != "unknown"


def test_with_no_timeline_the_snapshot_never_states_a_causal_ceiling(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert pair.timing.status == "unknown" and pair.claim_ceiling != "causal"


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
