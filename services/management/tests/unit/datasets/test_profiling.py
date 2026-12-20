"""The upload profile describes a table and changes none of it; personal columns keep no values."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pandas as pd

from management.datasets import profiling


@dataclass
class FakeIntake:
    frame: pd.DataFrame
    types: dict[str, str]
    exceptions: list[dict[str, Any]] = field(default_factory=list)
    coded_missing: dict[str, list[str]] = field(default_factory=dict)


def _intake() -> FakeIntake:
    frame = pd.DataFrame(
        {
            "score": [1, 5, 5, 4, None, 999],
            "title": ["Recomendo", None, "recomendo", "ok", "ok", "ok"],
            "contact": ["a@example.com", "b@example.com", None, "c@example.com", "x", "y"],
            "day": pd.to_datetime(
                ["2018-01-01", "2018-02-01", "2018-02-03", None, "2018-03-01", "2018-03-02"]
            ),
        }
    )
    return FakeIntake(
        frame,
        {"score": "integer", "title": "text", "contact": "text", "day": "datetime"},
        exceptions=[{"row": 4, "column": "score", "text": "n/a", "reason": "not a number"}],
        coded_missing={"score": ["999"]},
    )


def test_column_stats_count_cells_without_changing_values():
    intake = _intake()
    before = intake.frame.copy()

    stats = profiling.column_stats(intake)

    score = next(c for c in stats["columns"] if c["name"] == "score")
    assert (score["valid"], score["mismatched"], score["missing"], score["coded"]) == (4, 1, 0, 1)
    assert score["numeric"]["max"] == 5  # the code 999 is counted apart, not as a value
    assert score["histogram"] and score["unique"] == 3
    day = next(c for c in stats["columns"] if c["name"] == "day")
    assert day["missing"] == 1 and day["datetime"]["min"].startswith("2018-01-01")
    pd.testing.assert_frame_equal(intake.frame, before)


def test_privacy_reads_every_cell_and_the_header():
    found = profiling.privacy_scan(_intake())["columns"]
    assert found["contact"]["by"] == "values" and found["contact"]["matches"] == 3
    assert "title" not in found


def _row(check: str, result: dict) -> SimpleNamespace:
    return SimpleNamespace(
        status="done", error_kind=None, computed_at=datetime.now(UTC), result=result, check=check
    )


def test_a_personal_column_keeps_counts_but_no_values_when_masked():
    intake = _intake()
    version = SimpleNamespace(
        id="v1", sheet="", row_count=6, column_names=list(intake.frame.columns), output_sha256="h"
    )
    checks = {
        "column_stats": _row("column_stats", profiling.column_stats(intake)),
        "privacy": _row("privacy", profiling.privacy_scan(intake)),
    }

    shown = profiling.table_profile(version, checks, {}, masking=True)

    contact = next(c for c in shown["stats"]["columns"] if c["name"] == "contact")
    assert contact["masked"] and "top" not in contact and contact["valid"] == 5
    assert shown["personal_columns"] == ["contact"]
    assert shown["status"] == "profiling" and shown["progress"]["done"] == 2

    cleared = profiling.table_profile(version, checks, {"contact": False}, masking=True)
    assert "top" in next(c for c in cleared["stats"]["columns"] if c["name"] == "contact")
