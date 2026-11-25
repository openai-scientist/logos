"""A lead the agent records reaches the snapshot with the numbers the lead scan computed on the
exploration rows; with no lead the snapshot holds none; with the flag off nothing is recorded."""

from __future__ import annotations

import pytest

from logos_dataset import handoff
from tests.support import call, mapped, prepared

NOTE = {"why": "it may select who is in the group", "uncertainty": "exploration rows only"}


@pytest.mark.parametrize(
    ("columns", "flag"),
    [(["YearsCode", "Education"], True), ([], True), (["YearsCode"], False)],
)
def test_a_recorded_lead_reaches_the_snapshot_with_its_computed_numbers(tmp_path, columns, flag):
    ctx, ws = prepared(tmp_path, settings={"outcome_tasks": flag})
    mapped(ctx, ws)
    result = call(
        ctx, ws, "record_leads", target="JobSat", leads=[{"column": c, **NOTE} for c in columns]
    )
    leads = handoff.build_snapshot(ws).model_dump(mode="json").get("leads", [])
    if not flag:
        assert "error" in result and leads == []
        return
    assert [lead["column"] for lead in leads] == columns
    for lead in leads:
        assert lead["call"]["op"] == "lead_scan"
        assert lead["candidates"] == len(columns)
        assert 0 <= lead["p_value"] <= 1 and 0 <= lead["noise_bar"] <= 1 and lead["n"] > 0
        assert lead["why"] == NOTE["why"] and "finding_id" not in lead


def test_the_relations_the_agent_scans_read_the_exploration_rows_only(tmp_path):
    from logos_dataset import derived, screen, tables
    from logos_dataset.workspace import PRIMARY

    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    got = call(
        ctx, ws, "scan_relations", target="RemoteWork", columns=["YearsCode"], reads=["balance"]
    )

    def arms(rows):
        args = {
            "outcomes": ["JobSat"],
            "exposure": "RemoteWork",
            "covariates": ["YearsCode"],
            "min_cell": 5,
            "max_levels": 20,
            "rows": rows,
        }
        (found,) = tables.ask(
            ctx, ws, PRIMARY, [tables.call("balance", **args)], derived.recipe_of(ws)
        )
        return sum(found["balance"]["arms"].values())

    exploration = screen.exploration_rows(ws)
    everything = {**exploration, "parts": ["exploration", "confirmation", "reserve"]}
    assert sum(got["balance"]["arms"].values()) == arms(exploration)
    # positive control: reading the other parts too would change the answer
    assert arms(everything) > arms(exploration)
