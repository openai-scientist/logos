"""A task of the stage runs as code or one call unless a bench report justifies an agent."""

from __future__ import annotations

import pytest

from logos_dataset.modes import AGENT_PROOF, TASK_MODE, mode_of


def test_the_shipped_table_has_no_agent_without_a_report():
    for task in TASK_MODE:
        assert mode_of(task) in {"code", "single"} or task in AGENT_PROOF


def test_the_candidate_tasks_start_as_code():
    assert mode_of("investigate_finding") == "code"
    assert mode_of("assign_disposition") == "code"


def test_a_task_at_agent_without_a_report_is_refused():
    with pytest.raises(ValueError, match="no bench report"):
        mode_of("investigate_finding", {"investigate_finding": "agent"}, {})


def test_a_task_at_agent_with_a_report_is_accepted_and_only_for_that_task():
    modes = {"investigate_finding": "agent", "assign_disposition": "agent"}
    proof = {"investigate_finding": "plans/evidence/dataset-agent-arms/report.json"}
    assert mode_of("investigate_finding", modes, proof) == "agent"
    with pytest.raises(ValueError, match="no bench report"):
        mode_of("assign_disposition", modes, proof)


def test_a_mode_outside_the_three_is_refused_and_an_unknown_task_has_none():
    with pytest.raises(ValueError, match="not one of"):
        mode_of("investigate_finding", {"investigate_finding": "swarm"}, {})  # type: ignore[dict-item]
    with pytest.raises(KeyError, match="no mode"):
        mode_of("some_other_task")
