from types import SimpleNamespace
from unittest.mock import patch

from logos_data.objects import PhaseEntered, PhaseSummary, Verification

from management.workspace.data.studio_review import review_summary


class Record:
    def __init__(self, verification=None):
        self.verification = verification

    def items(self, kind):
        if kind is Verification:
            return [self.verification] if self.verification else []
        if kind is PhaseEntered:
            return [SimpleNamespace(plan="data", phase="publish")]
        if kind is PhaseSummary:
            return [SimpleNamespace(plan="data", phase="verify")]
        return []


def test_review_counts_and_recorded_objections():
    conditions = lambda n, passed: [  # noqa: E731
        {"name": str(i), "holds": i < passed, "why": "recorded"} for i in range(n)
    ]
    readiness = {
        "level": "exploration",
        "levels": [
            {"level": "exploration", "reached": True, "conditions": conditions(1, 1)},
            {"level": "analysis", "reached": False, "conditions": conditions(7, 5)},
            {"level": "confirmation", "reached": False, "conditions": conditions(5, 5)},
        ],
        "scoped": [],
    }
    progress = {
        "readiness": readiness,
        "clean_version": "v1",
        "verification": {"limitations": [{"kind": "coverage"}]},
        "constraints": [{"kind": "forbidden"}],
    }
    verification = SimpleNamespace(
        id="verify-1",
        clean_version="v1",
        conditions=[
            {"name": "rebuild", "holds": True},
            {"name": "steps", "holds": False, "error": "Rebuild failed"},
        ],
    )
    critique = {
        "state": "done",
        "object_id": "review-1",
        "version": 2,
        "limitations": [],
        "critique": {
            "disagreements": [
                {
                    "text": "Possible duplicates",
                    "status": "rejected",
                    "reason": "no evidence",
                    "critic_evidence": ["run-1"],
                    "assistant_evidence": [],
                }
            ]
        },
    }
    phase = SimpleNamespace(
        criteria={"integrity": SimpleNamespace(state="fail", why="failed", evidence={"id": "v1"})}
    )
    with (
        patch("management.workspace.data.studio_review.service.progress", return_value=progress),
        patch(
            "management.workspace.data.studio_review.service.phase_rows",
            return_value={"verify": phase},
        ),
    ):
        result = review_summary(Record(verification), critique, True)
    assert result["readiness"]["counts"] == {
        "total": 13,
        "available": 13,
        "passed": 11,
        "blocked": 2,
        "unavailable": 0,
    }
    assert result["readiness"]["level"] == "exploration"
    assert result["verification"]["counts"]["passed"] == 1
    assert result["verification"]["checks"][1]["why"] == "Rebuild failed"
    assert result["workflow"]["summarized_phases"] == ["verify"]
    assert "completed_phases" not in result["workflow"]
    assert result["publication"]["published"] is True
    assert len(result["blockers"]["phases"]) == 1
    assert result["critique"]["disagreements"][0]["assistant_evidence"] == []
    assert result["limitations"]["total"] == 1


def test_empty_legacy_progress_and_stale_critique():
    with (
        patch("management.workspace.data.studio_review.service.progress", return_value={}),
        patch("management.workspace.data.studio_review.service.phase_rows", return_value={}),
    ):
        result = review_summary(Record(), {"state": "stale"}, False)
    assert result["readiness"]["assessed"] is False
    assert result["readiness"]["level"] is None
    assert result["verification"]["counts"] is None
    assert result["critique"]["state"] == "stale"
    assert result["critique"]["total"] == 0


def test_legacy_long_critique_displays_recorded_text_and_raw_index():
    objection = "  Possible duplicate records. " * 30
    reason = "  Evidence remains uncertain. " * 30
    critique = {
        "state": "stale",
        "critique": {
            "disagreements": [
                {
                    "text": objection,
                    "status": "open",
                    "resolved": {"choice": "critic", "reason": reason},
                },
                {"text": "No decision", "status": "unreproduced"},
            ]
        },
    }
    with (
        patch("management.workspace.data.studio_review.service.progress", return_value={}),
        patch("management.workspace.data.studio_review.service.phase_rows", return_value={}),
    ):
        result = review_summary(Record(), critique, False)
    first, second = result["critique"]["disagreements"]
    assert result["critique"]["state"] == "stale"
    assert first["status"] == "open"
    assert first["objection"] == objection
    assert first["decision"]["reason"] == reason
    assert len(first["display"]["objection"]) <= 200
    assert len(first["display"]["decision_reason"]) <= 200
    assert first["display"]["decision_choice"] == "critic"
    assert first["display"]["raw_index"] == 0
    assert second["display"]["raw_index"] == 1
    assert second["display"]["decision_choice"] is None
    assert second["critic_evidence"] is None
