"""A gap of the questionnaire in plain words: the tool offers only the open gaps, prints its rules,
refuses a sentence that does not match the gap with the rule and the fix, and the reading survives
a new screening."""

from __future__ import annotations

from typing import Any

import pytest

from logos_dataset.workspace import put
from tests.support import call, meanings, prepared

GATE: dict[str, Any] = {
    "id": "screen:gated_missing:JobSat:Employment",
    "check_id": "gated_missing",
    "category": "completeness",
    "columns": ["JobSat", "Employment"],
    "levels": ["Student", "Retired"],
    "counts": {"n_missing": 40, "n_closed": 38, "n_rows": 200},
    "statistic": {"name": "gated_share", "value": 0.95},
    "text": "No row whose Employment is Student or Retired has a value of JobSat.",
}
GOOD = (
    "JobSat is empty when Employment is Student or Retired, probably because it asks only people "
    "with a job."
)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(
        ws,
        "question_map",
        [{"column": "JobSat", "kind": "outcome"}, {"column": "Employment", "kind": "exposure"}],
    )
    put(ws, "findings", [GATE])
    return ctx, ws


def explain(state, **args: Any) -> dict[str, Any]:
    ctx, ws = state
    return call(ctx, ws, "explain_finding", **{"finding": GATE["id"], "explanation": GOOD, **args})


@pytest.fixture
def tested_state(tmp_path):
    import io

    import pandas as pd

    from tests.support import pair

    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    frame["Studies"] = ["yes" if e == "Not employed" else "no" for e in frame["Employment"]]
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    gate = {
        **GATE,
        "id": "screen:gated_missing:RemoteWork:Employment",
        "columns": ["RemoteWork", "Employment"],
        "levels": ["Not employed"],
        "text": "No row whose Employment is Not employed has a value of RemoteWork.",
    }
    put(ws, "question_map", [{"column": "RemoteWork", "kind": "exposure"}])
    put(ws, "findings", [gate])
    return ctx, ws, gate


SAID = "RemoteWork is empty when Employment is Not employed, probably because it asks only workers."


def test_a_test_may_not_read_the_outcome_or_a_column_of_the_gap(tested_state):
    ctx, ws, gate = tested_state
    put(ws, "outcome", {"column": "JobSat"})
    for column in ("JobSat", "Employment", "Nothing"):
        result = call(
            ctx,
            ws,
            "explain_finding",
            finding=gate["id"],
            explanation=SAID,
            test={"column": column, "levels": ["x"]},
        )
        assert "error" in result and result["next"], column
