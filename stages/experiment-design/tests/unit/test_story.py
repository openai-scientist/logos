"""The stage story is built by code from the analysis plan."""

from logos_contract.actions import Level
from logos_contract.artifacts import StageStory, marks_of
from logos_engine.harness import Actor, DecisionEntry, Workspace
from logos_engine.harness.journal import HarnessState, Journal

from logos_experiment_design.story import build_story


def _logged(ctx, ws: Workspace, *actions: str) -> Workspace:
    entries = [
        DecisionEntry(
            action=a,
            level=Level.must_ask,
            policy_version="v",
            actor=Actor.agent,
            presence="present",
            args_digest="d",
            outcome="done",
            chosen="approve",
            answered_by="researcher",
        )
        for a in actions
    ]
    state = HarnessState(versions={n: ws.versions(n) for n in ws.names()}, entries=entries)
    return Workspace(ctx, Journal(ctx, state, persist=False))  # type: ignore[arg-type]


def test_the_story_holds_estimand_set_margin_power_lock_and_code_decided_lines(locked):
    ctx, ws = locked
    story = build_story(_logged(ctx, ws, "experiment_design.lock_plan"))
    facts = {f.key: f for f in story.facts}

    assert facts["h.H1.exposure"].value == "RemoteWork" and facts["h.H1.outcome"].value == "JobSat"
    assert facts["h.H1.covariates"].value == 5 and facts["h.H1.covariate.c0"].value == "WorkExp"
    assert facts["h.H1.margin"].value == 0.5 and "half a point" in facts["h.H1.margin_source"].value
    assert 0 <= facts["h.H1.power"].value <= 1 and facts["h.H1.power"].source == "hypothesis:H1"
    assert (
        len(facts["lock.spec_hash"].value) == 64 and facts["lock.locked_by"].value == "researcher"
    )
    assert {"adjustment_set", "dag", "power_curve"} <= {f.kind for f in story.figures}

    assert story.decisions[0].action == "experiment_design.lock_plan"
    assert story.decisions[0].confirmed
    code = [d for d in story.decisions if d.actor == "code"]
    assert code and all(not d.confirmed and "Why:" in d.proposal for d in code)


def test_every_mark_in_every_sentence_resolves_and_the_bytes_repeat(locked):
    ctx, ws = locked
    logged = _logged(ctx, ws, "experiment_design.a", "experiment_design.b")
    first, second = build_story(logged), build_story(logged)
    assert first.model_dump_json() == second.model_dump_json()
    assert len([d for d in first.decisions if d.actor != "code"]) == 2
    keys = {f.key for f in first.facts}
    texts = [lim.text for lim in first.limitations] + [f.caption for f in first.figures]
    assert all(m in keys for text in texts for m in marks_of(text))
    StageStory.model_validate_json(first.model_dump_json())


def test_a_plan_without_a_lock_has_no_lock_facts(planned):
    _, ws = planned
    assert not [f for f in build_story(ws).facts if f.key.startswith("lock.")]
