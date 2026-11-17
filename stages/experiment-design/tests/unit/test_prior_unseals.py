"""The lock question names each planned claim that earlier runs on this dataset file already
unsealed. The note labels the plan and never refuses the lock."""

import re

from logos_contract import PriorUnseal
from logos_engine.harness import bound_workspace

from logos_experiment_design.tools import design_tools
from logos_experiment_design.tools.lock import LOCK_PLAN, claim_words, not_fresh_note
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
    assert not_fresh_note(ws) == ""
    assert "Not fresh" not in lock_question_words(ws)


def test_the_note_says_what_not_fresh_means_and_counts_the_runs_without_naming_them(tmp_path):
    _, ws = world.world(
        tmp_path,
        prior_unseals=[
            prior(KEY, "run-a", "run-b"),
            prior(KEY, "run-b", "run-c", scope="ffffffffffff"),
            prior("unrelated->claim", "run-z"),
        ],
    )
    note = not_fresh_note(ws)
    assert "Not fresh:" in lock_question_words(ws)
    assert note.count("Not fresh:") == 1
    assert "earlier runs already saw this result on this file" in note
    assert "H1 (remote work and job satisfaction): 3 earlier runs" in note
    assert "run-" not in note and "->" not in note and "_" not in note
    # H2 tests none of those claims, but it was chosen after the researcher's four runs unsealed
    assert note.endswith(
        "Chosen after earlier results: 4 earlier runs of yours on this file unsealed results on "
        "the same rows before H2, H3 were chosen, so they are exploratory too."
    )


def test_runs_of_other_owners_name_no_claim_chosen_after_them(tmp_path):
    theirs = PriorUnseal(claim_key=KEY, claim_scope="a1b2c3d4e5f6", count=2, other_owner_count=2)
    _, ws = world.world(tmp_path, prior_unseals=[theirs])
    note = not_fresh_note(ws)
    assert "H1 (remote work and job satisfaction): 2 earlier runs" in note
    assert "Chosen after" not in note and "H2" not in note


def test_one_earlier_run_is_said_in_the_singular(tmp_path):
    _, ws = world.world(tmp_path, prior_unseals=[prior(KEY, "run-a")])
    assert "H1 (remote work and job satisfaction): 1 earlier run." in not_fresh_note(ws)


def test_the_lock_question_shows_the_plan_to_a_novice(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    text = lock_question_words(ws)
    first = ws.get("hypotheses")[0]["id"]
    assert f"{first} (primary):" in text
    assert "Adjusts for:" in text and "Smallest effect that matters:" in text
    dag = ws.get("dags").get(first)
    if dag:
        assert ", ".join(dag["adjustment_set"]) in text
    rule = ws.get("decision_rules")[first]
    assert f"{rule['sesoi']} ({rule['sesoi_source_kind']}:" in text
    assert (
        "Rows: confirmation 80% (2400 rows), reserve 20% (600 rows); the counts are of the rows "
        "with every question column filled." in text
    )
    assert "answer no and type what to change" in text and len(text) < 2500


def test_a_claim_key_is_said_without_its_direction_or_code_marks():
    assert (
        claim_words("sleep+stress|exam_performance|>0") == "sleep and stress and exam performance"
    )
    assert claim_words("age|pay|!=0") == "age and pay"


def test_a_run_whose_plan_could_not_be_read_is_counted_and_said(tmp_path):
    _, ws = world.world(tmp_path, prior_unseals=[prior("", "run-x")])
    note = not_fresh_note(ws)
    assert "1 earlier run on this dataset file" in note and "could not be read" in note
    assert "run-x" not in note and "Not fresh:" not in note


def test_the_note_carries_no_estimate_and_the_lock_still_runs(tmp_path):
    ctx, ws = world.world(tmp_path, prior_unseals=[prior(KEY, "run-a")])
    world.fill(ctx, ws, until="lock")
    note = not_fresh_note(ws)
    assert note and not re.search(r"\d+\.\d+", note)
    assert call(ctx, ws, "lock_plan").get("ok")
