"""S2 at the snapshot: the published profile of the table holds a statistic of the outcome computed
on the exploration rows and on no confirmation row."""

from __future__ import annotations

import json

import pandas as pd
from logos_tables.split import CONFIRMATION, EXPLORATION, split_labels

from logos_dataset import handoff, items, tables
from logos_dataset.workspace import (
    PRIMARY,
    VALUE_STATISTICS,
    shown_to_a_model,
)
from tests.fixtures import pair
from tests.support import mapped, prepared


def _mean_of_the_outcome(ctx, ws, part: int | None) -> float:
    split = ws.get("split")
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
    frame = tables.read_table(ctx, PRIMARY)
    units = None if split.get("unit_column") is None else frame[split["unit_column"]]
    labels = split_labels(len(frame), sha, split["fractions"], units, frame, split["outcomes"])
    cells = pd.to_numeric(frame["JobSat"], errors="coerce")
    return float(cells.mean() if part is None else cells[labels == part].mean())


def _high_outcome_on_a_confirmation_row(tmp_path):
    """The run of a table whose JobSat is 11, above every other value, on one row that the split
    puts among the rows that confirm."""
    for row in range(40):
        frame = pair.primary_frame().copy()
        frame.loc[row, "JobSat"] = "11"
        folder = tmp_path / str(row)
        folder.mkdir()
        ctx, ws = prepared(folder, primary=frame.to_csv(index=False).encode("utf-8"))
        before = shown_to_a_model(ws, "data_card")
        mapped(ctx, ws)
        split = ws.get("split")
        sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
        read = tables.read_table(ctx, PRIMARY)
        labels = split_labels(len(read), sha, split["fractions"], None, read, split["outcomes"])
        if labels[row] == CONFIRMATION and split.get("unit_column") is None:
            return ctx, ws, before
    raise AssertionError("no row of the first 40 fell among the rows that confirm")


def _job_sat(card) -> dict:
    return next(v for v in card["variables"] if v["name"] == "JobSat")


def test_the_card_and_the_draft_range_read_no_outcome_value_of_the_rows_that_confirm(tmp_path):
    ctx, ws, before = _high_outcome_on_a_confirmation_row(tmp_path)
    # the positive control: the card reads every row, so before the question names the outcome it
    # shows the 11 of the row that confirms
    assert _job_sat(before)["summary"]["max"] == 11
    shown = _job_sat(shown_to_a_model(ws, "data_card"))
    assert all(shown["summary"][key] is None for key in VALUE_STATISTICS)
    assert all(x["count"] is None for x in shown["values"])
    explored = ws.get("table_profile")["columns"]["JobSat"]["statistics"]
    assert explored["max"] < 11
    [draft] = [
        line
        for line in map(json.loads, items.data_check_draft(ws).splitlines())
        if line["columns"] == ["JobSat"]
    ]
    assert draft["params"]["max"] < 11


def test_the_profile_of_the_outcome_is_computed_on_the_exploration_rows_only(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    profile = handoff.build_snapshot(ws).table_profile
    assert profile["rows"]["part"] == "exploration"
    published = profile["columns"]["JobSat"]["statistics"]["mean"]
    on_exploration = _mean_of_the_outcome(ctx, ws, EXPLORATION)
    # the positive control: the profile does hold the outcome's statistic, on the rows it names
    assert abs(published - on_exploration) < 1e-4 * on_exploration
    # the rows it must not use give another number, so the check can tell them apart
    for other in (CONFIRMATION, None):
        assert abs(_mean_of_the_outcome(ctx, ws, other) - on_exploration) > 1e-3 * on_exploration
        assert abs(published - _mean_of_the_outcome(ctx, ws, other)) > 1e-3 * on_exploration
