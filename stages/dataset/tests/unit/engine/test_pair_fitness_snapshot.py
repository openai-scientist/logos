"""The snapshot carries one fitness entry per pair of the question map."""

from __future__ import annotations

from logos_tables.firewall import WITHHELD

from logos_dataset import handoff, screen
from logos_dataset.workspace import put
from tests.support import call, mapped, prepared


def test_the_snapshot_has_the_pair_of_the_question_map_with_its_complete_rows(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    counted = ws.get("pair_complete")
    assert [p[:2] for p in counted["pairs"]] == [["RemoteWork", "JobSat"]]
    assert 0 < counted["pairs"][0][2] <= counted["rows"]
    pair = handoff.build_snapshot(ws).pair_fitness[0]
    assert (pair.exposure, pair.outcome) == ("RemoteWork", "JobSat")
    assert pair.sample_strength.status != "unknown" and pair.missing.status != "unknown"


def test_the_snapshot_keeps_the_working_question_as_the_agents_reading(tmp_path):
    ctx, ws = prepared(tmp_path, kind="test", away=True)
    original = "I work on employee wellbeing and want to use this survey to find a useful result."
    put(ws, "intent", {**ws.get("intent"), "objective": original})
    working = "How does work setting relate to job satisfaction among surveyed developers?"
    reason = "The survey measures work setting and satisfaction within this sample."
    call(
        ctx, ws, "map_question", question=working, input_kind="goal", reason=reason,
        requirements=[
            {"label": "work setting", "kind": "exposure", "columns": ["RemoteWork"],
             "coverage": "exact"},
            {"label": "satisfaction", "kind": "outcome", "columns": ["JobSat"],
             "coverage": "exact"},
        ],
    )
    snapshot = handoff.build_snapshot(ws).model_dump(mode="json")
    assert {row["question"] for row in snapshot["question_map"]} == {working}
    assert snapshot["question_reading"] == {
        "question": working, "input_kind": "goal", "reason": reason,
    }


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
