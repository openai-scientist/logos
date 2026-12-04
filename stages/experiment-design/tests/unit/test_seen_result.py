"""A claim the researcher may have seen, or that an earlier run unsealed, keeps its label
exploratory."""

from logos_analysis.verdict import weak_confirmation
from logos_contract import PriorUnseal
from logos_contract.handoff_decisions import PRIOR_LOOK, PRIOR_LOOK_SUBJECT, Decision

from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.decision import label_for
from tests.support import world
from tests.support.world import call

KEY = "remote_work->job_satisfaction"


def _prior(key, *run_ids):
    return PriorUnseal(claim_key=key, claim_scope="a1b2c3d4e5f6", run_ids=list(run_ids), count=1)


def _diagnosed(tmp_path, **world_args):
    ctx, ws = world.world(tmp_path, **world_args)
    world.fill(ctx, ws, until="timing")
    entry = ws.get("diagnosis")["H1"]
    return ctx, ws, entry


def _label(ws):
    return next(h["label"] for h in assemble(ws).hypotheses if h["id"] == "H1")


def test_a_researcher_who_saw_the_data_gets_exploratory_even_with_power_and_a_clean_twin(tmp_path):
    ctx, ws, entry = _diagnosed(tmp_path)
    ctx.reply = ("researcher", "other", "I looked at the average job satisfaction by group.")
    assert call(ctx, ws, "record_prior_knowledge")["status"] == "recorded"
    assert label_for(ws, "H1", entry) == "exploratory"
    # the rule already set is settled by code, with the reason in the plan
    assert _label(ws) == "exploratory"
    reason = next(h["label_reason"] for h in assemble(ws).hypotheses if h["id"] == "H1")
    assert "already looked at this data" in reason


def test_a_look_the_researcher_stated_at_an_earlier_stage_holds_the_claim_back(tmp_path):
    """Their words at a question of the hypothesis stage, recorded there as a ``prior_look``,
    reach the plan as recorded prior knowledge, whatever the design agent asks."""
    said = Decision(
        id="prior_look:data#1",
        kind=PRIOR_LOOK,
        subject=PRIOR_LOOK_SUBJECT,
        value="seen",
        by="researcher",
        reason="An earlier run on this file gave the opposite of my prediction.",
        status="confirmed",
        answer_ref="quote:said:prior-look",
        stage="hypothesis",
        at="2026-11-24",
    )
    held = world.set_dict()
    held["decisions"] = [*held.get("decisions", []), said.model_dump(mode="json")]
    _, ws, entry = _diagnosed(tmp_path, hypothesis_set=held)
    assert label_for(ws, "H1", entry) == "exploratory"
    h1 = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
    assert h1["prior_knowledge"] == {
        "status": "recorded",
        "text": said.reason,
        "reason": "",
        "declared_by": "researcher",
        "declared_at_stage": "hypothesis",
        "verified": False,
    }
    assert weak_confirmation(h1) is not None


def test_a_claim_an_earlier_run_unsealed_is_exploratory_and_so_is_one_chosen_after_it(tmp_path):
    _, ws, entry = _diagnosed(tmp_path, prior_unseals=[_prior(KEY, "run-a")])
    assert label_for(ws, "H1", entry) == "exploratory"
    assert _label(ws) == "exploratory"
    # H2 is another claim, but it was chosen after the researcher's run-a unsealed its results on
    # the same rows: it is not fresh either
    other = ws.get("diagnosis")["H2"]
    assert label_for(ws, "H2", other) == "exploratory"
    reason = next(h["label_reason"] for h in assemble(ws).hypotheses if h["id"] == "H2")
    assert "chosen after 1 earlier run of the researcher on this file" in reason


def test_runs_of_other_owners_leave_a_claim_they_did_not_test_confirmatory(tmp_path):
    """Positive control of the rule above: the researcher saw none of another owner's results, so
    only the claim those runs tested is not fresh."""
    theirs = PriorUnseal(claim_key=KEY, claim_scope="a1b2c3d4e5f6", count=2, other_owner_count=2)
    _, ws, entry = _diagnosed(tmp_path, prior_unseals=[theirs])
    assert label_for(ws, "H1", entry) == "exploratory"
    # H3 has power and a clean twin (the twin of the pay of H2 cuts its tails, a limit of its own)
    assert label_for(ws, "H3", ws.get("diagnosis")["H3"]) == "confirmatory"
