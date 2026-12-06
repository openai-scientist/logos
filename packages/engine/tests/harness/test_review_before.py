"""A review that cannot answer before a pinned action is a gap; the question still goes out. The
agent that answers the challenges before the question cannot overrule the researcher (S4)."""

import asyncio
import json
from dataclasses import replace

import pytest
from logos_contract import REVIEW_FINDINGS
from logos_contract.handoff_decisions import (
    COVARIATE_ROLE,
    Challenge,
    RolePart,
    RoleParts,
    TimePart,
)
from pydantic import BaseModel

from logos_engine import Tool, decisions, research_ledger
from logos_engine.answering import OptionSets
from logos_engine.challenges import AnswerArgs, answer_challenges, answer_tool
from logos_engine.context import Answer
from logos_engine.harness import (
    REVIEWERS_FAILED,
    Actor,
    Reviewer,
    Workspace,
    no_fix,
    to_engine_spec,
)
from logos_engine.harness.spec import ASK_REVIEW_SHOWN, challenge_block
from logos_engine.testing import EngineHarness, tool_reply
from logos_engine.testing.backoff import Backoff

from .toy_engine import (
    PINNED_REPLIES,
    SELECT_SET,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    ScriptedLLM,
    ToyCtx,
    published,
)

SUBJECT = "hours->score:need"


def _part(answer: str) -> RolePart:
    return RolePart(answer=answer, sentence="judged at enrolment, before any homework")


#: Parts that make need a common cause of the pair.
COMMON_CAUSE = RoleParts(
    exposure_changes_it=_part("no"),
    outcome_changes_it=_part("no"),
    it_changes_exposure=_part("yes"),
    it_changes_outcome=_part("yes"),
    fixed=TimePart(answer="before", sentence="judged at enrolment"),
)


@pytest.mark.parametrize(("by", "changes"), [("researcher", False), ("agent", True)])
def test_an_agents_answer_never_overrules_the_researchers_record(by, changes):
    held, target = decisions.record(
        [],
        kind=COVARIATE_ROLE,
        subject=SUBJECT,
        value="mediator",
        by=by,
        stage="toy",
        reason="need follows the homework",
        **(
            {
                "answer": Answer(
                    option_id="pick",
                    label="pick",
                    text="",
                    by="researcher",
                    gate_id="g1",
                    sets=[OptionSets(kind=COVARIATE_ROLE)],
                )
            }
            if by == "researcher"
            else {}
        ),
    )
    raised = Challenge(id="toy-review-1", stage="toy", issue="the dictionary dates need first")
    held = decisions.challenge(held, target.id, raised)
    ws = Workspace(ToyCtx([]))
    ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)
    args = AnswerArgs(
        record_id=target.id,
        challenge_id=raised.id,
        answer="change",
        reason="need is judged at enrolment, so it comes first",
        parts=COMMON_CAUSE,
    )
    answer_tool(ws, "toy").run(None, args)
    after = decisions.of_workspace(ws)
    current = decisions.in_force(after, COVARIATE_ROLE, SUBJECT)
    states = [c.state for r in after for c in r.challenges]
    assert (current.value, current.by) == (
        ("common_cause", "agent") if changes else ("mediator", by)
    )
    assert states == (["changed"] if changes else ["open"])


class _Role(BaseModel):
    value: str


@pytest.mark.parametrize(("replaces", "state"), [(True, "changed"), (False, "open")])
def test_a_challenge_shows_changed_when_its_record_is_no_longer_in_force(replaces, state):
    """The question shows the state of the record a reader acts on, even when the agent changed
    the record with its own tool and never answered the challenge."""
    held, target = decisions.record(
        [],
        kind=COVARIATE_ROLE,
        subject=SUBJECT,
        value="mediator",
        by="agent",
        stage="toy",
        reason="need follows the homework",
    )
    raised = Challenge(id="toy-review-1", stage="toy", issue="the dictionary dates need first")
    held = decisions.challenge(held, target.id, raised)
    first = [("set_role", {"value": "common_cause"})] if replaces else []
    ctx = ToyCtx([tool_reply(*first, ("finish", {"note": "done"}))])
    ws = Workspace(ctx)
    ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)

    def set_role(_, args: _Role) -> dict:
        decisions.note(
            ws,
            kind=COVARIATE_ROLE,
            subject=SUBJECT,
            value=args.value,
            by="agent",
            stage="toy",
            reason="the dictionary dates need at enrolment",
        )
        return {"ok": True}

    tool = Tool("set_role", "Set the role.", _Role, set_role, mutates=True, memo=False)
    changed = asyncio.run(answer_challenges(ctx, ws, "toy", "You decide roles.", [tool]))
    states = [c.state for r in decisions.of_workspace(ws) for c in r.challenges]
    assert (changed, states) == (replaces, [state])


class Shared(ScriptedLLM):
    def __call__(self, role, config, usage, settings=None):
        return self


def _counting(log: list[str], raises: Exception | None = None) -> Reviewer:
    wording = TOY_WITH_REVIEW.reviewers[0]

    async def review(ctx, obj):
        log.append("review")
        if raises is not None:
            raise raises
        return await wording.review(ctx, obj)

    return replace(wording, review=review)


def _spec(log: list[str], *, reviewed: bool = True, raises: Exception | None = None):
    return replace(
        TOY_WITH_PINNED,
        reviewers=[_counting(log, raises)],
        review_object="greeting",
        fix=no_fix,
        reviewed_actions={SELECT_SET.name: "greeting"} if reviewed else {},
    )


async def _gate(h, run_id):
    pause = Backoff()
    async with asyncio.timeout(5):
        while not (gate := (await h.state(run_id))["open_gate"]):
            await pause()
    return gate


async def test_a_reviewer_that_fails_is_a_gap_and_the_question_still_goes_out(tmp_path):
    log: list[str] = []
    async with EngineHarness(
        to_engine_spec(_spec(log, raises=RuntimeError("model down"))),
        tmp_path,
        client_factory=Shared(PINNED_REPLIES),
    ) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert "The review by wording gave no answer: RuntimeError: model down" in gate["prompt"]
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, body = published(h)
        # the review that did not run is published as such, never as no review or a clean one
        (report,) = (
            json.loads(c)
            for m, c in h.platform.artifacts.values()
            if m.schema_id == REVIEW_FINDINGS
        )
        (done,) = h.platform.of_type("review.completed")
    assert report["findings"] == [] and "RuntimeError: model down" in report["incomplete"]
    assert done.payload["passed"] is False and done.payload["artifact_id"] is not None
    assert gaps == ["review by wording not done: RuntimeError: model down"]
    assert body == {"greeting": "Hello world"} and log == ["review"]


def test_a_review_that_did_not_run_is_a_limit_the_next_stage_reads(tmp_path):
    ws = Workspace(ToyCtx([]))
    assert not [e for e in research_ledger.entries(ws) if e.id.startswith("review_not_done")]
    ws.put(REVIEWERS_FAILED, {"wording": "ProviderUnavailable: timed out"}, Actor.code)
    (held,) = [e for e in research_ledger.entries(ws) if e.id.startswith("review_not_done")]
    assert held.kind == "limit" and "ProviderUnavailable: timed out" in held.value


def test_a_challenge_still_standing_is_never_cut_from_the_question():
    opening = (True, "Points the review raised:")
    open_ones = [(False, f"- open {n}") for n in range(5)]
    settled = [(True, f"- settled {n}") for n in range(5)]
    shown = challenge_block([opening, *settled[:3], *open_ones, *settled[3:]], "en").split("\n")
    assert [line for line in shown if line.startswith("- open")] == [x for _, x in open_ones]
    assert len([line for line in shown if line.startswith("- settled")]) == ASK_REVIEW_SHOWN
