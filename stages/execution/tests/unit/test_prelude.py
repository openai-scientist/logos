"""The prelude: inputs, lock check, rehearsal, dry runs and the posting of the envelope."""

import dataclasses
import io

import pandas as pd
import pytest
from logos_engine import StepError

from logos_execution import names
from logos_execution.workspace import mapping
from tests.support import world

ESTIMATE_KEYS = {"value", "ci_low", "ci_high", "p_value", "estimate"}


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    w = world.build(tmp_path_factory.mktemp("good"))
    return w, *world.prepared(w)


def test_the_prelude_writes_the_inputs_and_matches_the_files_to_the_sources(good):
    w, ctx, ws = good
    assert ws.get("plan")["id"] == "analysis-plan" and ws.get("lock")["id"] == "analysis-lock"
    assert set(ws.get("files")) == {"primary", "validation"}
    assert ws.get("files")["primary"]["role"] == "primary"
    assert ws.get("limits")["permutation_k"] == 12
    assert ws.get("lock_check") == [] and ws.get("skipped") == {}


def test_the_rehearsal_and_the_dry_runs_of_every_program_are_written(good):
    _, _, ws = good
    assert [e["hypothesis_id"] for e in ws.get("rehearsal")] == ["H1", "H2"]
    assert all(e["answer_equal"] and e["golden_equal"] for e in ws.get("rehearsal"))
    assert set(ws.get("dry_runs")) == {
        "H1-main",
        "H1-fork-1",
        "H1-negative-control",
        "H2-main",
        "H2-fork-1",
    }
    assert ws.get("drift") == []


def test_every_program_is_posted_with_the_right_kind_and_only_a_receipt_stays(good):
    _, ctx, ws = good
    envelope = ws.get("envelope")
    assert {k: v["envelope"] for k, v in envelope.items()} == {
        "H1-main": "confirmatory",
        "H2-main": "confirmatory",
        "H1-fork-1": "robustness",
        "H1-negative-control": "robustness",
        "H2-fork-1": "robustness",
        "H1-sensitivity": "robustness",
        "H2-sensitivity": "robustness",
    }
    assert set(ctx.platform.entries) == set(envelope)
    for entry_id, receipt in envelope.items():
        assert receipt["result_sha256"] == ctx.platform.entries[entry_id].result_sha256
        assert "seconds" not in ctx.platform.entries[entry_id].result


def test_no_object_before_the_unseal_holds_an_estimate(good):
    _, _, ws = good
    # the plan's golden outputs are estimates on the design's twin, made before the lock
    for name in set(ws.names()) - {"plan"}:
        found = set(world.keys(ws.get(name)))
        assert not found & ESTIMATE_KEYS, (name, found & ESTIMATE_KEYS)


def test_the_negative_control_release_is_logged(good):
    _, _, ws = good
    releases = [e for e in ws.get("envelope_log") if e["kind"] == "release"]
    assert [r["columns"] for r in releases] == [["w"]]
    assert len(releases[0]["answer_sha256"]) == 64


def test_seeds_count_from_the_lock(good):
    from logos_execution import programs
    from logos_execution.workspace import base_seed, lock_of, plan_of

    _, _, ws = good
    base = base_seed(lock_of(ws))
    assert base == int(ws.get("lock")["spec_hash"][:8], 16)
    seeds = {s.entry_id: base + s.index for s in programs.slots(plan_of(ws))}
    assert len(set(seeds.values())) == 5 and seeds["H1-main"] == base


def test_a_tampered_plan_posts_nothing_and_the_lock_check_says_why(tmp_path):
    w = world.tampered(world.build(tmp_path))
    ctx, ws = world.prepared(w)
    assert any("hashes to" in p for p in ws.get("lock_check"))
    assert ctx.platform.entries == {}
    assert ws.get("rehearsal") == [] and ws.get("dry_runs") == {}
    assert "lock check" in ws.get("skipped")["envelope"]
    assert mapping(ws, "envelope") == {}


def test_a_primary_source_without_its_file_is_a_lock_problem(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path), with_primary=False)
    (problem,) = ws.get("lock_check")
    assert problem.startswith("the file of source primary (sha ")
    assert "needs the local node" in problem
    assert ctx.platform.entries == {}


def test_a_snapshot_without_a_split_is_a_lock_problem_in_plain_words(tmp_path):
    w = world.build(tmp_path)
    ctx, ws = world.prepared(dataclasses.replace(w, snapshot={**w.snapshot, "split": {}}))
    (problem,) = ws.get("lock_check")
    assert problem.startswith("the dataset snapshot has no split")
    assert "KeyError" not in problem and "dataset stage ended before it decided one" in problem
    assert ctx.platform.entries == {}
    assert ws.get("rehearsal") == [] and "lock check" in ws.get("skipped")["envelope"]


def test_the_primary_and_the_validation_table_are_found_by_their_sha256_in_any_order(tmp_path):
    from logos_execution.workspace import held, validation_frame

    w = world.build(tmp_path)
    reversed_inputs = [*w.inputs()[:3], *reversed(w.inputs()[3:])]
    ctx = world.StubCtx(w, reversed_inputs, None)
    from logos_engine.harness import Workspace, bound_workspace

    from logos_execution.prelude import prelude_inputs

    ws = Workspace(ctx)
    with bound_workspace(ws):
        prelude_inputs(ctx, ws)
        assert {k: v["role"] for k, v in ws.get("files").items()} == {
            "primary": "primary",
            "validation": "validation",
        }
        assert len(held(ctx, ws).primary) == len(w.frame)
        second = validation_frame(ctx, ws, "validation")
    assert list(second.columns) == list(pd.read_csv(io.BytesIO(w.validation_csv)).columns)
    assert len(second) == len(pd.read_csv(io.BytesIO(w.validation_csv)))
    assert len(second) != len(w.frame)  # the other file: not the primary


def test_a_run_without_the_lock_is_refused(tmp_path):
    w = world.build(tmp_path)
    ctx = world.StubCtx(w, [i for i in w.inputs() if i.ref.schema_id != names.LOCK], None)
    from logos_engine.harness import Workspace

    from logos_execution.prelude import prelude_inputs

    with pytest.raises(StepError) as raised:
        prelude_inputs(ctx, Workspace(ctx))
    message = str(raised.value)
    assert raised.value.code == "INVALID_PARAMS" and "the lock" in message
    assert "ended without a locked plan" in message and "finish the items it lists" in message
    assert "Run the experiment design stage first" not in message


def test_a_failed_post_is_an_error_entry_and_a_rerun_repairs_it(tmp_path):
    w = world.build(tmp_path)
    ctx = world.StubCtx(w, w.inputs(), None)
    original = ctx.platform.post
    state = {"fail": True}

    def refusing(entry):
        if state["fail"] and entry.entry_id == "H2-main":
            from logos_engine import EnvelopeRefused

            raise EnvelopeRefused("LOCK_UNKNOWN", "No lock with this id was sent.")
        return original(entry)

    ctx.platform.post = refusing
    from logos_engine.harness import Workspace, bound_workspace

    from logos_execution.prelude import PRELUDE

    ws = Workspace(ctx)
    with bound_workspace(ws):
        for step in PRELUDE:
            step(ctx, ws)
    assert "LOCK_UNKNOWN" in ws.get("envelope")["H2-main"]["error"]
    state["fail"] = False
    done = world.call(ctx, ws, "rerun_program", entry_id="H2-main")
    assert done["ok"] and "result_sha256" in ws.get("envelope")["H2-main"]
    (deviation,) = ws.get("deviations")
    assert deviation["what"] == "rerun of H2-main"
    assert deviation["why"].startswith("rerun after a technical failure: the Platform refused")


def _run_prelude(ctx, steps=None):
    from logos_engine.harness import Workspace, bound_workspace

    from logos_execution.prelude import PRELUDE

    ws = Workspace(ctx)
    with bound_workspace(ws):
        for step in steps or PRELUDE:
            step(ctx, ws)
    return ws


def test_a_post_the_platform_fails_is_an_error_entry_and_the_run_goes_on(tmp_path):
    from logos_engine.publish import PlatformError

    w = world.build(tmp_path)
    ctx = world.StubCtx(w, w.inputs(), None)
    original = ctx.platform.post

    def failing(entry):
        if entry.entry_id == "H2-main":
            raise PlatformError("Platform rejected /envelope: HTTP 404", code="NOT_FOUND")
        return original(entry)

    ctx.platform.post = failing
    ws = _run_prelude(ctx)
    envelope = ws.get("envelope")
    assert "NOT_FOUND" in envelope["H2-main"]["error"]
    assert envelope["H2-main"]["error"].startswith("the Platform could not take the post")
    assert {k for k, v in envelope.items() if "result_sha256" in v} == {
        "H1-main",
        "H1-fork-1",
        "H1-negative-control",
        "H2-fork-1",
        "H1-sensitivity",
        "H2-sensitivity",
    }


def test_a_closed_stage_run_ends_the_prelude_and_keeps_the_receipts_posted_before_it(tmp_path):
    from logos_engine.harness import Workspace, bound_workspace
    from logos_engine.publish import PlatformClosed

    from logos_execution.prelude import PRELUDE

    w = world.build(tmp_path)
    ctx = world.StubCtx(w, w.inputs(), None)
    original = ctx.platform.post

    def closing(entry):
        if entry.entry_id == "H2-main":
            raise PlatformClosed("Platform closed the stage run")
        return original(entry)

    ctx.platform.post = closing
    ws = Workspace(ctx)
    with bound_workspace(ws), pytest.raises(PlatformClosed):
        for step in PRELUDE:
            step(ctx, ws)
    assert "result_sha256" in ws.get("envelope")["H1-main"]


def test_the_sensitivity_slots_come_last_so_that_no_program_seed_moves(good):
    from logos_execution import programs
    from logos_execution.workspace import plan_of

    _, _, ws = good
    plan = plan_of(ws)
    plain = programs.slots(plan)
    both = programs.slots(plan, sensitivity=True)
    assert both[: len(plain)] == plain
    extra = both[len(plain) :]
    assert [s.entry_id for s in extra] == ["H1-sensitivity", "H2-sensitivity"]
    assert all(s.kind == programs.SENSITIVITY and s.envelope_kind == "robustness" for s in extra)
    assert [s.index for s in both] == list(range(len(both)))
