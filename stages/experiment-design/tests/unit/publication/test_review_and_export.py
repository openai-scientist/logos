"""Rules of the researcher view and the draft export, kept from the retired CLI tests."""

import hashlib
import json

from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.publication.plan import export, render_review


def make_run(tmp_path):
    source = tmp_path / "hypothesis.md"
    source.write_bytes(b"# Hypothesis\r\nExact input.\r\n")
    store = RunStore.create(tmp_path / "runs", [source], {}, {})
    plan = "# Plan\r\nKeep exact reviewed bytes.\r\n"
    store.write(3, "draft_plan.md", plan)
    store.complete(3, inputs=[(1, "hypothesis.md")], outputs=["draft_plan.md"])
    store.update(
        plan_stage=3, plan_name="draft_plan.md", plan_hash=hashlib.sha256(plan.encode()).hexdigest()
    )
    return store, plan


def test_review_shows_pending_acceptance_and_exact_plan(tmp_path):
    store, _ = make_run(tmp_path)
    text = render_review(store)
    assert "Researcher acceptance: pending" in text
    assert "incomplete draft" in text and "Keep exact reviewed bytes." in text


def test_review_header_lists_assumptions_and_the_stop_reason(tmp_path):
    store, _ = make_run(tmp_path)
    store.event(
        "assumption.recorded",
        {
            "question": "Which control?",
            "options": ["A", "B"],
            "default": 2,
            "chosen": "B",
            "step": "s2_framing",
            "attempt": 1,
        },
    )
    store.event("workflow.stop", {"reason": "Run token allowance exceeded"})
    text = render_review(store)
    assert "Assumed: B" in text and "Which control?" in text
    assert "The run ended early: Run token allowance exceeded" in text


def test_export_draft_keeps_exact_bytes_and_discloses_status(tmp_path):
    store, plan = make_run(tmp_path)
    destination = tmp_path / "published"
    export(store, destination, allow_draft=True)
    assert (destination / "exp_plan.md").read_bytes() == plan.encode()
    metadata = json.loads((destination / "publication.json").read_text())
    assert metadata["approval"] == "pending" and metadata["scientific_status"] == "incomplete"
    assert metadata["assumptions"] == []


def test_export_refuses_a_draft_without_the_explicit_flag(tmp_path):
    import pytest

    from logos_experiment_design.contracts import WorkflowError

    store, _ = make_run(tmp_path)
    with pytest.raises(WorkflowError, match="incomplete"):
        export(store, tmp_path / "out")
