"""A decision log line records what was proposed, what the researcher saw and chose, what they
typed and which workspace objects the action wrote."""

from logos_contract.actions import CATALOGUE

from logos_engine.harness import Actor, DecisionEntry, Outcome
from logos_engine.harness.journal import HarnessState

SELECT = CATALOGUE["hypothesis.select_set"]


async def test_a_refused_question_logs_proposal_options_choice_and_typed_words(pipeline, ctx):
    ctx.replies = ["other"]
    ctx.texts = ["Drop the last covariate"]

    async def run():
        raise AssertionError("a refused action must not run")

    out = await pipeline.submit(SELECT, {"k": 2}, Actor.agent, run, text="keep two hypotheses")
    entry = pipeline.entries()[-1]
    assert out is Outcome.refused
    assert entry.proposal == "keep two hypotheses"
    assert entry.options == ["Approve", "Reject"]
    assert entry.chosen == "other"
    assert entry.typed == "Drop the last covariate"
    assert entry.answered_by == "researcher"
    assert entry.affected == []


async def test_an_approved_action_logs_the_objects_it_wrote(pipeline, ctx, ws):
    ctx.replies = ["approve"]

    async def run():
        ws.put("selection", {"ids": [1]}, Actor.agent)
        ws.put("selection", {"ids": [1, 2]}, Actor.agent)
        ws.put("note", "x", Actor.agent)

    assert await pipeline.submit(SELECT, {}, Actor.agent, run) is Outcome.done
    entry = pipeline.entries()[-1]
    assert entry.chosen == "approve" and entry.options == ["Approve", "Reject"]
    assert entry.affected == ["selection", "note"]
    assert entry.proposal.startswith("hypothesis.select_set")


async def test_an_action_that_writes_nothing_has_no_affected_objects(pipeline, ws):
    ws.put("before", 1, Actor.agent)

    async def run():
        return None

    assert await pipeline.submit(SELECT, {}, Actor.user, run) is Outcome.done
    entry = pipeline.entries()[-1]
    assert entry.affected == [] and entry.options == [] and entry.chosen == ""
    assert entry.answered_by == ""  # no question was put


def test_a_log_line_without_the_new_fields_still_loads():
    old = {
        "action": "toy.x",
        "level": "auto",
        "policy_version": "v",
        "actor": "agent",
        "presence": "present",
        "args_digest": "abc",
        "outcome": "done",
    }
    entry = DecisionEntry.model_validate(old)
    assert (entry.proposal, entry.options, entry.chosen, entry.affected) == ("", [], "", [])
    assert HarnessState.model_validate({"entries": [old]}).entries[0].affected == []


async def test_the_workspace_lists_a_copy_of_the_decision_log(pipeline, ctx):
    from logos_engine.harness import Workspace
    from logos_engine.harness.journal import Journal

    journal = Journal(ctx, HarnessState(), persist=False)
    ws = Workspace(ctx, journal)
    assert ws.decision_entries() == []
    assert Workspace(ctx).decision_entries() == []
    journal.state.entries.append(
        DecisionEntry(
            action="toy.x",
            level="auto",
            policy_version="v",
            actor="agent",
            presence="present",
            args_digest="d",
            outcome="done",
        )
    )
    listed = ws.decision_entries()
    assert [e.action for e in listed] == ["toy.x"]
    listed.clear()
    assert len(ws.decision_entries()) == 1
