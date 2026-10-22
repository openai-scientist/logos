"""A rerun gets the science workspace of the prior run under its own run id."""

import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES

from logos_experiment_design.engine import build_spec
from logos_experiment_design.workspace import Workspaces, reuse_workspace
from tests.unit.steps.test_analysis_role import WITH_CARD, open_run, run_ctx
from tests.unit.steps.test_inputs import HYPOTHESES


def test_the_copied_workspace_opens_under_the_new_run_id(tmp_path):
    ctx, run = open_run(tmp_path, WITH_CARD)
    run.store.write(2, "frame.md", "framing")
    run.store.complete(2, [(1, "hypothesis.md")], ["frame.md"])
    run.store.event("note", {"text": "kept"})
    rerun = run_ctx(tmp_path / "in2", WITH_CARD)
    rerun.run_id = "run-2"

    reuse_workspace(tmp_path / "ws" / ctx.run_id, tmp_path / "ws" / "run-2", ctx.run_id, "run-2")

    opened = Workspaces(tmp_path / "ws").open(rerun, listen=False)
    store = opened.store
    assert store.state.run_id == "run-2" and store.state.role == "analysis"
    assert store.valid(1) and store.valid(2) and store.read(2, "frame.md") == "framing"
    assert any(e["kind"] == "note" for e in store.events())
    # the prior workspace is untouched
    assert Workspaces(tmp_path / "ws").open(ctx, listen=False).store.state.run_id == ctx.run_id


def test_a_prior_run_without_a_workspace_copies_nothing(tmp_path):
    (tmp_path / "prior").mkdir()
    reuse_workspace(tmp_path / "prior", tmp_path / "new", "run-1", "run-2")
    assert not (tmp_path / "new").exists()


def test_a_failed_copy_leaves_no_workspace(tmp_path, monkeypatch):
    ctx, _ = open_run(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)])
    prior = tmp_path / "ws" / ctx.run_id
    (prior / "workspace" / ctx.run_id / "checkpoint.json").write_text("not json")
    with pytest.raises(ValueError):
        reuse_workspace(prior, tmp_path / "ws" / "run-2", ctx.run_id, "run-2")
    assert not (tmp_path / "ws" / "run-2" / "workspace").exists()


def test_the_engine_opts_in_and_registers_the_workspace_hook(tmp_path):
    spec = build_spec(tmp_path)
    assert spec.reuses_prior_run and spec.reuse_prior is reuse_workspace
