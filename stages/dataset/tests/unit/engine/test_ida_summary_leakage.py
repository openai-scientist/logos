"""The data-check summary of the snapshot says what the outcome's own leakage reading found: the
screening's leakage entry is skipped for the columns it does not read (dates, identifiers), and
that partial skip must not stand for a leakage reading that was made."""

from __future__ import annotations

import pytest

from logos_dataset import handoff
from logos_dataset.workspace import put
from tests.support import mapped, prepared


def _leakage(ws) -> dict:
    checks = handoff.build_snapshot(ws).ida_summary["checks"]
    return next(c for c in checks if c["check_id"] == "leakage")


@pytest.mark.parametrize(
    ("held", "result", "n_findings"),
    [
        (None, "not_applicable", None),  # control: the outcome has not read the columns
        ({"outcome": "JobSat", "flags": [], "judged": True}, "none_found", None),
        (
            {
                "outcome": "JobSat",
                "flags": [{"column": "Pay", "flag": "near_copy"}],
                "judged": True,
            },
            "found",
            1,
        ),
        ({"outcome": "JobSat", "flags": [], "judged": False}, "not_applicable", None),
        ({"outcome": "Other", "flags": [], "judged": True}, "not_applicable", None),
    ],
    ids=["unread", "none", "one_flag", "not_judged", "another_outcome"],
)
def test_the_leakage_row_follows_the_outcomes_reading_not_a_stale_skip(
    tmp_path, held, result, n_findings
):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    put(ws, "skipped_checks", [*ws.get("skipped_checks"), _stale_skip()])
    if held is not None:
        put(ws, "leakage", held)
    row = _leakage(ws)
    assert row["result"] == result and row.get("n_findings") == n_findings


def _stale_skip() -> dict:
    return {"check_id": "leakage", "columns": ["JobSat", "ResponseId"], "reason": "not_read"}
