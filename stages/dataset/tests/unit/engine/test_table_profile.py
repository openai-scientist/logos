"""S2 at the snapshot: the published profile of the table holds a statistic of the outcome computed
on the exploration rows and on no confirmation row."""

from __future__ import annotations

import pandas as pd
from logos_tables.split import CONFIRMATION, EXPLORATION, split_labels

from logos_dataset import handoff, tables
from logos_dataset.workspace import PRIMARY
from tests.support import mapped, prepared


def _mean_of_the_outcome(ctx, ws, part: int | None) -> float:
    split = ws.get("split")
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
    frame = tables.read_table(ctx, PRIMARY)
    units = None if split.get("unit_column") is None else frame[split["unit_column"]]
    labels = split_labels(len(frame), sha, split["fractions"], units, frame, split["outcomes"])
    cells = pd.to_numeric(frame["JobSat"], errors="coerce")
    return float(cells.mean() if part is None else cells[labels == part].mean())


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
