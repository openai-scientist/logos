"""The lock question names each planned claim that earlier runs on this dataset file already
unsealed. The note labels the plan and never refuses the lock."""

import re

from logos_contract import PriorUnseal
from logos_engine.harness import bound_workspace

from logos_experiment_design.tools import design_tools
from logos_experiment_design.tools.lock import LOCK_PLAN, not_fresh_note
from tests.support import world
from tests.support.world import call

KEY = "remote_work->job_satisfaction"


def prior(key: str, *run_ids: str, scope: str = "a1b2c3d4e5f6") -> PriorUnseal:
    return PriorUnseal(claim_key=key, claim_scope=scope, run_ids=list(run_ids), count=len(run_ids))


def lock_question_words(ws) -> str:
    held = next(t for t in design_tools() if t.action == LOCK_PLAN)
    with bound_workspace(ws):
        return held.describe(None)


def test_a_first_run_has_no_note(tmp_path):
    _, ws = world.world(tmp_path)
    assert ws.get("prior_unseals") == []
    assert not_fresh_note(ws) == "" and lock_question_words(ws) == ""


def test_the_note_names_each_claim_with_its_count_and_run_ids(tmp_path):
    _, ws = world.world(
        tmp_path,
        prior_unseals=[
            prior(KEY, "run-a", "run-b"),
            prior(KEY, "run-b", "run-c", scope="ffffffffffff"),
            prior("unrelated->claim", "run-z"),
        ],
    )
    note = lock_question_words(ws)
    assert note.count("Not fresh:") == 1
    assert f"H1 ({KEY}) was already unsealed by 3 earlier run(s)" in note
    assert "run-a, run-b, run-c" in note
    assert "run-z" not in note and "H2" not in note


def test_a_run_whose_plan_could_not_be_read_is_counted_and_said(tmp_path):
    _, ws = world.world(tmp_path, prior_unseals=[prior("", "run-x")])
    note = not_fresh_note(ws)
    assert "1 earlier run(s)" in note and "could not be read (run-x)" in note
    assert "Not fresh:" not in note


def test_the_note_carries_no_estimate_and_the_lock_still_runs(tmp_path):
    ctx, ws = world.world(tmp_path, prior_unseals=[prior(KEY, "run-a")])
    world.fill(ctx, ws, until="lock")
    note = not_fresh_note(ws)
    assert note and not re.search(r"\d+\.\d+", note)
    assert call(ctx, ws, "lock_plan").get("ok")
