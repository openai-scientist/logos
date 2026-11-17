"""A result the researcher may have seen keeps its label exploratory, and a claim whose emulation of
the target trial fails reads as an association."""

from logos_contract import PriorUnseal

from logos_experiment_design.plan import assemble
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.tools.decision import label_for
from logos_experiment_design.tools.estimands import DefineArgs, describe_estimands
from logos_experiment_design.workspace import emulation_held
from tests.support import world
from tests.support.world import call

KEY = "remote_work->job_satisfaction"


def _prior(key, *run_ids):
    return PriorUnseal(claim_key=key, claim_scope="a1b2c3d4e5f6", run_ids=list(run_ids), count=1)


def _diagnosed(tmp_path, **world_args):
    ctx, ws = world.world(tmp_path, **world_args)
    world.fill(ctx, ws, until="forecasts")
    entry = ws.get("diagnosis")["H1"]
    return ctx, ws, entry


def _label(ws):
    return next(h["label"] for h in assemble(ws).hypotheses if h["id"] == "H1")


def test_with_no_prior_sight_the_label_follows_the_diagnosis(tmp_path):
    _, ws, entry = _diagnosed(tmp_path)
    assert entry["power"]["value"] >= 0.8 and not entry.get("label_limits")
    assert label_for(ws, "H1", entry) == "confirmatory"


def test_a_researcher_who_saw_the_data_gets_exploratory_even_with_power_and_a_clean_twin(tmp_path):
    ctx, ws, entry = _diagnosed(tmp_path)
    ctx.reply = ("researcher", "other", "I looked at the average job satisfaction by group.")
    assert call(ctx, ws, "record_prior_knowledge")["status"] == "recorded"
    assert label_for(ws, "H1", entry) == "exploratory"
    # the rule already set is settled by code, with the reason in the plan
    assert _label(ws) == "exploratory"
    reason = next(h["label_reason"] for h in assemble(ws).hypotheses if h["id"] == "H1")
    assert "already looked at this data" in reason


def test_none_seen_and_no_reply_leave_the_label_alone(tmp_path):
    for option in ("approve", "reject"):
        (tmp_path / option).mkdir()
        ctx, ws, entry = _diagnosed(tmp_path / option)
        ctx.reply = ("researcher", option, "")
        call(ctx, ws, "record_prior_knowledge")
        assert label_for(ws, "H1", entry) == "confirmatory"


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
    assert label_for(ws, "H2", ws.get("diagnosis")["H2"]) == "confirmatory"


def test_a_run_of_the_researcher_whose_claims_could_not_be_read_still_was_seen(tmp_path):
    _, ws, entry = _diagnosed(tmp_path, prior_unseals=[_prior("", "run-x")])
    assert label_for(ws, "H1", entry) == "exploratory"


def test_the_decision_rule_is_refused_with_the_seen_reason(tmp_path):
    ctx, ws = world.world(tmp_path, prior_unseals=[_prior(KEY, "run-a")])
    world.fill(ctx, ws, until="design_diagnosis")
    call(ctx, ws, "run_diagnosis", hypothesis_ids=["H1"])
    refused = call(ctx, ws, "set_decision_rule", **{**world.RULES[0], "label": "confirmatory"})
    assert "the label must be exploratory" in refused["error"]
    assert "the claim is not fresh: 1 earlier run" in refused["error"]


def _emulation_fails(ws):
    world.place_tier(ws, "RemoteWork", "after")  # the tier of the outcome: neither comes first


def test_a_failed_emulation_has_no_the_effect_of_in_the_estimand_text(fresh):
    ctx, ws = fresh
    held = describe_estimands(DefineArgs.model_validate(world.ESTIMANDS), ws)
    assert "H1: the effect of RemoteWork" in held
    _emulation_fails(ws)
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    failed = describe_estimands(DefineArgs.model_validate(world.ESTIMANDS), ws)
    assert "H1: the association between RemoteWork and JobSat" in failed
    assert "H1: the effect of" not in failed


def test_a_failed_emulation_says_association_in_every_verdict_row(fresh):
    ctx, ws = fresh
    _emulation_fails(ws)
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    rule = {"direction": "> 0", "sesoi": 0.5, "sesoi_source_kind": "researcher"}
    for direction in ("> 0", "≈ 0"):
        rows = interpretation("H1", {**rule, "direction": direction}, "confirmatory", False)
        text = " ".join(row["statement"] for row in rows)
        assert "the effect inside" not in text and "the effect is beyond" not in text
        assert "association" in text
    supported = interpretation("H1", rule, "confirmatory", False)[0]["statement"]
    assert "adjusted association, not the effect a randomised trial would give" in supported
    held = " ".join(r["statement"] for r in interpretation("H1", rule, "confirmatory"))
    assert "the effect inside the margin" in held and "randomised trial" not in held
    assert emulation_held(ws, "H1") is False
