"""The current plan is the reviewed bytes: an edited plan is stale until it is set again."""

import pytest

from logos_experiment_design.contracts import WorkflowError
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.publication import current_plan
from logos_experiment_design.workspace import set_plan


def _store(tmp_path) -> RunStore:
    source = tmp_path / "hypothesis.md"
    source.write_text("## H1: a claim\n", encoding="utf-8")
    store = RunStore.create(tmp_path / "runs", [source], {}, {})
    store.write(4, "revised_plan.md", "# Plan\n## Experiment E1\n")
    return store


def test_no_plan_set_is_refused(tmp_path):
    with pytest.raises(WorkflowError, match="No plan"):
        current_plan(_store(tmp_path))


def test_plan_edited_after_it_was_set_is_stale_until_set_again(tmp_path):
    store = _store(tmp_path)
    set_plan(store, 4, "revised_plan.md")
    assert current_plan(store) == "# Plan\n## Experiment E1\n"
    store.update(review_complete=True, approval="approved")
    store.write(4, "revised_plan.md", "# Plan\n## Experiment E1 changed\n")
    with pytest.raises(WorkflowError, match="stale"):
        current_plan(store)
    set_plan(store, 4, "revised_plan.md")
    assert current_plan(store).endswith("changed\n")
    assert store.state.review_complete is False and store.state.approval == "pending"
