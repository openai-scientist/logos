"""Who approves a cleaning step (spec 9.3) and what ``step.applied`` keeps of it (9.5)."""

from types import SimpleNamespace

import pytest

from management.workspace.data import service
from management.workspace.data.service import CleaningPolicy, applied_of


def _step(step_class: str, basis: str = "evidence", kind: str = "map_values"):
    return SimpleNamespace(
        id="s1", kind=kind, step_class=step_class, basis=basis, columns=["contract_type"],
        findings=["finding-1"], reason="one label written two ways", proposed_by="agent:assistant",
        reviewer="agent:assistant", evidence=["documentextract-1", "run-2"], params={"a": 1},
        state="approved",
    )  # fmt: skip


@pytest.fixture
def waits(monkeypatch):
    def check(step, mode, policy=None):
        work = SimpleNamespace(steps=lambda: [step])
        monkeypatch.setattr(service, "cleaning", lambda _record: work)
        return service.researcher_approves(None, step.id, mode, policy)

    return check


def test_guided_and_code_always_wait(waits):
    assert waits(_step("format"), "guided")
    assert waits(_step("value", kind="code"), "auto", CleaningPolicy(auto_assumption=True))


def test_format_and_evidenced_values_are_the_agents_outside_guided(waits):
    assert not waits(_step("format"), "together")
    assert not waits(_step("value"), "together")


def test_assumptions_are_the_agents_only_in_auto_when_the_policy_allows(waits):
    step = _step("value", basis="assumption")
    assert waits(step, "auto")  # the default keeps it with the researcher
    assert waits(step, "together", CleaningPolicy(auto_assumption=True))
    assert not waits(step, "auto", CleaningPolicy(auto_assumption=True))


def test_dropping_rows_waits_unless_auto_mode_lifts_the_confirmation(waits):
    step = _step("rows")
    assert waits(step, "auto")
    assert waits(step, "together", CleaningPolicy(confirm_destructive=False))
    assert not waits(step, "auto", CleaningPolicy(confirm_destructive=False))


def test_the_policy_reads_the_workspace_settings():
    assert CleaningPolicy.of({}) == CleaningPolicy()
    assert CleaningPolicy.of({"cleaning.auto_assumption": True}).auto_assumption


def test_applied_keeps_mode_hashes_impact_and_predicted_findings():
    before = SimpleNamespace(id="cleanversion-1", tier2_sha256="a" * 64)
    after = SimpleNamespace(id="cleanversion-2", tier2_sha256="b" * 64)
    impact = {
        "cells_changed": 8, "rows_dropped": 0, "outcome_touched": False,
        "findings": {"gone": [{"check": "label_variants", "kind": "label_variant",
                               "columns": ["contract_type"]}], "new": []},
    }  # fmt: skip
    applied = applied_of(_step("value", basis="assumption"), before, after, impact,
                         mode="auto", by_agent=True)  # fmt: skip

    assert applied["mode"] == "auto" and applied["approved_by"] == "agent"
    assert applied["before"]["sha256"] == "a" * 64 and applied["after"]["id"] == "cleanversion-2"
    assert applied["impact"] == {"cells_changed": 8, "rows_dropped": 0, "outcome_touched": False}
    assert applied["predicted_findings"]["gone"][0]["check"] == "label_variants"
    assert applied["evidence_kinds"] == ["computation", "document"]
    assert applied["limitation"] and applied["reversible"]
    assert len(applied["params_sha256"]) == 64
