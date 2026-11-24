"""A dataset on the researcher's machine: the stage sends ``execution`` jobs to a Local Node
(here a fake one over the world's own table) and computes nothing itself."""

from __future__ import annotations

import pytest
from logos_contract import DatasetSnapshot, JobResult
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.harness.loop import peek

from logos_execution import items, programs
from logos_execution.data import tables
from logos_execution.data.results import program_result
from logos_execution.local import GAP, is_local
from logos_execution.prelude import PRELUDE, _clean
from logos_execution.workspace import DataUnavailable, card_for, cards_of, lock_of, plan_of
from tests.support import world
from tests.support.node import STORAGE_LOCAL, FakeNode, release


def local_run(made, node):
    """A workspace after the prelude, on a dataset the Platform does not hold."""
    ctx = world.StubCtx(
        made, made.inputs(with_primary=False, with_validation=False), None, params=STORAGE_LOCAL
    )
    ctx.run_job_blocking = node.run_job_blocking
    ws = Workspace(ctx)
    with bound_workspace(ws):
        for step in PRELUDE:
            step(ctx, ws)
    return ctx, ws


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("local"))


def slot_of(ws, entry_id):
    return next(s for s in programs.slots(plan_of(ws), sensitivity=True) if s.entry_id == entry_id)


def test_a_local_run_checks_the_lock_with_a_prelude_job(made):
    node = FakeNode(made)
    ctx, ws = local_run(made, node)
    assert is_local(ctx) and ws.get("lock_check") == []
    assert all(r.kind == "execution" for r in node.requests)
    assert _clean(ws) is None
    # the same table under a plan that is not the locked plan
    tampered = world.tampered(made)
    _, bad = local_run(tampered, FakeNode(tampered))
    assert bad.get("lock_check") and "spec hash" in bad.get("lock_check")[0]
    assert _clean(bad) == "the lock check found problems, so nothing was computed or posted"


def test_a_local_rehearsal_comes_from_the_prelude_job(made):
    node = FakeNode(made)
    _, ws = local_run(made, node)
    assert [e["hypothesis_id"] for e in ws.get("rehearsal")] == ["H1", "H2"]
    assert all(e["answer_equal"] and e["golden_equal"] for e in ws.get("rehearsal"))
    assert ws.get("files")["primary"]["content_sha256"]
    assert ws.get("skipped") == {"dry_runs": GAP + "dry run"}


def test_a_local_prelude_without_a_replayable_design_release_sends_no_program(made):
    node = FakeNode(made)
    node.override = lambda request: JobResult(
        status="done",
        runner_version="local-node/0.1.0",
        execution={
            "lock_check": [],
            "rehearsal": [
                {
                    "hypothesis_id": "H1",
                    "answer_equal": False,
                    "golden_equal": False,
                    "problem": "the Local Node could not replay the logged Design release",
                },
            ],
            "cards": {},
        },
    )
    _, ws = local_run(made, node)
    assert ws.get("lock_check") == []
    assert "could not replay the logged Design release" in ws.get("blind_end")[0]
    assert ws.get("envelope") == {}
    assert node.ops() == ["prelude"]


def test_the_prelude_job_runs_once_per_run(made):
    node = FakeNode(made)
    ctx, ws = local_run(made, node)
    with bound_workspace(ws):
        assert set(cards_of(ctx, ws)) == {"H1", "H2"}
        assert card_for(ctx, ws, "H1", []).variable("y") is not None
        # a column the card lacks is a gap, as when the cloud has no card
        with pytest.raises(DataUnavailable, match="Not computed on the Local Node: card widened"):
            card_for(ctx, ws, "H1", ["site"])
    assert node.ops().count("prelude") == 1


def test_local_fork_uses_columns_in_the_locked_rehearsal_release(tmp_path):
    made = world.build(tmp_path, fork_columns=True)
    node = FakeNode(made)
    ctx, ws = local_run(made, node)
    before = len(node.requests)
    slot = slot_of(ws, "H1-fork-1")
    with bound_workspace(ws):
        assert ws.get("rehearsal")[0]["golden_equal"]
        card = card_for(ctx, ws, "H1", ["age", "site"])
        assert card.variable("age") and card.variable("site")
        computed = programs.compute(ctx, ws, slot)
    assert computed.get("estimate")
    assert node.ops().count("prelude") == 1
    assert node.ops()[before:] == ["program"]


def test_a_local_main_program_is_computed_by_a_program_job(made):
    node = FakeNode(made)
    ctx, ws = local_run(made, node)
    slot = slot_of(ws, "H1-main")
    with bound_workspace(ws):
        got = programs.compute(ctx, ws, slot)
        program, card = programs.resolve(ctx, ws, slot)
    request = node.requests[-1]
    ask = request.execution
    assert request.kind == "execution" and ask.op == "program" and ask.kind == "main"
    assert ask.program.experiment_id == "H1-main"
    assert ask.seed == programs.base_seed(lock_of(ws)) + slot.index
    assert got["experiment_id"] == "H1-main" and "seconds" not in got
    # what the cloud computes over the same rows, but for the counts the Node rounds down
    snapshot = DatasetSnapshot.model_validate(made.snapshot)
    frame = tables.load_primary(made.folder / "so.csv", "so.csv", snapshot)
    cloud = program_result(
        program,
        card,
        frame,
        tables.part_rows(tables.part_labels(frame, snapshot), "confirmation"),
        ask.seed,
        ask.permutation_k,
        kind="main",
    )
    cloud.pop("seconds")
    assert got.pop("second_path") == {
        "status": "unproven",
        "reason": GAP + "independent recomputation",
    }
    assert got == {**cloud, **release(cloud)}


def test_a_local_job_that_is_not_computed_gives_a_program_without_estimate(made):
    node = FakeNode(made)
    ctx, ws = local_run(made, node)
    node.override = lambda r: (
        JobResult(status="not_computed", runner_version="0.1.0", error="disclosure")
        if r.execution.op == "program"
        else None
    )
    with bound_workspace(ws):
        got = programs.compute(ctx, ws, slot_of(ws, "H1-main"))
    assert got["not_computed"] == "disclosure" and got["estimate"] is None and got["n_used"] == 0
    assert got["experiment_id"] == "H1-main" and "seconds" not in got


def test_a_sealed_plan_is_explained_in_the_confirmatory_check_before_unseal(made):
    node = FakeNode(made)
    node.override = lambda r: (
        JobResult(status="not_computed", runner_version="0.1.0", error="plan_sealed")
        if r.execution.op == "program"
        else None
    )
    _, ws = local_run(made, node)
    assert ws.get("unseal") is None
    rows = peek(items.CONTRACT, ws)
    check = next(row for row in rows if row["key"] == "confirmatory")
    assert check["state"] == "green"  # The refusal is posted as a gap with a receipt.
    assert check["reason"].startswith("plan_sealed: ")
    assert "Start the study on a new data file." in check["reason"]


def test_a_local_sensitivity_slot_is_a_gap_not_a_failure(made):
    node = FakeNode(made)
    ctx, ws = local_run(made, node)
    before = len(node.requests)
    with bound_workspace(ws):
        got = programs.compute(ctx, ws, slot_of(ws, "H1-sensitivity"))
    assert got["estimate"] is None and got["n_used"] == 0
    assert got["sensitivity"]["gap"] == "Not computed on the Local Node: sensitivity"
    assert len(node.requests) == before


def test_a_locked_plan_with_a_cleaning_recipe_is_a_gap_and_sends_nothing(made):
    node = FakeNode(made)
    snapshot = {**made.snapshot, "cleaning_recipe": {"steps": [{"op": "drop_duplicates"}]}}
    recipe = world.World(
        made.folder,
        made.frame,
        made.primary_csv,
        made.validation_csv,
        snapshot,
        made.plan,
        made.lock,
        made.labels,
    )
    _, ws = local_run(recipe, node)
    assert ws.get("lock_check") == ["Not computed on the Local Node: cleaning recipe"]
    assert node.requests == []


def test_an_uploaded_dataset_never_sends_an_execution_job(made):
    node = FakeNode(made)
    for params in ({}, {"dataset": {"storage": "upload"}}):
        ctx, ws = world.prepared(made, params=params)
        assert not is_local(ctx) and ws.get("lock_check") == []
        assert not hasattr(ctx, "run_job_blocking")
    assert node.requests == []
