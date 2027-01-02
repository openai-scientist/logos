from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from logos_contract import (
    EventEnvelope,
    Finding,
    ReviewFindings,
)


def finding(**kwargs):
    return Finding.model_validate(
        dict(
            finding_id="F1-1",
            anchor={"locator": "item:H2"},
            severity="major",
            issue="Missing baseline",
            author="reviewer",
        )
        | kwargs
    )


def event(event_type="hypothesis.screen.scored", **kwargs):
    return EventEnvelope.model_validate(
        dict(
            source_seq=1,
            type=event_type,
            event_class="activity",
            step_key="screen",
            actor="agent",
            summary="Scored one paper",
            occurred_at=datetime.now(UTC),
        )
        | kwargs
    )


@pytest.mark.parametrize("blocking,passed", [(True, True), (False, False)])
def test_passed_must_match_blocking_findings(blocking, passed):
    with pytest.raises(ValidationError):
        ReviewFindings(
            round=1,
            reviewed_artifact_id="a",
            reviewer_model="review",
            findings=[finding(severity="blocking" if blocking else "major")],
            passed=passed,
        )


@pytest.mark.parametrize(
    "kind,phase,step,payload",
    [
        ("run.phase_changed", "drafting", None, {"from": None}),
        ("run.step_changed", None, "screen", {"from": None}),
        ("run.gate_closed", None, None, {"gate_id": "g", "action": "approve", "actor": "user"}),
        ("review.completed", None, None, {"round": 1, "passed": True, "artifact_id": "a"}),
        (
            "artifact.delivered",
            None,
            None,
            {
                "artifact_id": "a",
                "schema": "hypothesis.hypotheses/v1",
                "version": 1,
                "primary": True,
            },
        ),
        ("run.published", "published", None, {"artifact_id": "a"}),
        ("run.cancelled", "cancelled", None, {}),
        (
            "run.cost",
            None,
            None,
            {"usage": {"stage": {"input_tokens": 10, "output_tokens": 2, "cached_tokens": 4}}},
        ),
    ],
)
def test_lifecycle_payloads(kind, phase, step, payload):
    event(kind, event_class="lifecycle", phase=phase, step_key=step, payload=payload)
