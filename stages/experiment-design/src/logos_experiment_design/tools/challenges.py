"""answer_challenge, and the fix of the design review: a confirmed finding about a decision record
is attached to it as an open challenge, and the agent answers each one.

The plan is computed and diagnosed before the review, so the fix changes no program: the agent
keeps a record with a reason that names the finding, or, for the role of a third column, states
new parts and code derives the role again. A challenge left unanswered stays open on its record,
and the finding that rests on the record lists it."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_decisions import COVARIATE_ROLE, RoleParts, parts_words, role_of
from logos_engine import Finish, Tool
from logos_engine.agent import AgentLimits, run_agent
from logos_engine.context import RunContext
from logos_engine.decisions import OBJECT, answer, attach_review, open_challenges, review_view
from logos_engine.harness import (
    Actor,
    HarnessFinding,
    HarnessTool,
    Workspace,
    current_tools,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_experiment_design import ledger, names
from logos_experiment_design.tools.common import refuse

ANSWER_CHALLENGE = ActionType(
    name="experiment_design.answer_challenge", group=ActionGroup.object_drafting
)
TOOL = "answer_challenge"


class AnswerArgs(BaseModel):
    record_id: str = Field(description="The id of the challenged record.")
    challenge_id: str = Field(description="The id of the challenge you answer.")
    answer: Literal["keep", "change"] = Field(
        description="keep: the record stands, for the reason you give. change: replace the role "
        "of a third column with the parts you now state."
    )
    reason: str = Field(
        min_length=20,
        description="Why, in plain sentences, naming the challenge id you answer.",
    )
    parts: RoleParts | None = Field(
        default=None, description="With change: the parts of the role, each with its sentence."
    )


def _put(ws: Workspace, held: list[Any]) -> None:
    ws.put(OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)


def _answer(ctx: RunContext, args: AnswerArgs) -> dict[str, Any]:
    ws = current_workspace()
    held = ledger.records(ws)
    found = {(r.id, c.id): (r, c) for r, c in open_challenges(held)}
    if (args.record_id, args.challenge_id) not in found:
        listed = ", ".join(f"{r} / {c}" for r, c in found) or "none"
        return refuse(f"no open challenge {args.challenge_id} on {args.record_id}; open: {listed}")
    if args.challenge_id not in args.reason:
        return refuse(f"name the challenge you answer ({args.challenge_id}) in the reason")
    record, _ = found[(args.record_id, args.challenge_id)]
    if args.answer == "keep":
        _put(ws, answer(held, record.id, args.challenge_id, "kept", args.reason))
        return {"record_id": record.id, "kept": True}
    if record.kind != COVARIATE_ROLE or args.parts is None:
        return refuse(
            "only the role of a third column changes here, with its parts; a plan part is "
            "changed before the lock, so keep this record with your reason"
        )
    written = ledger.write(
        ws,
        kind=COVARIATE_ROLE,
        subject=record.subject,
        value=role_of(args.parts),
        by="agent",
        reason=parts_words(args.parts),
        evidence_refs=record.evidence_refs,
        parts=args.parts,
    )
    if written is None or written.id == record.id:
        return refuse("the record in force did not change; keep it with your reason instead")
    _put(ws, answer(ledger.records(ws), record.id, args.challenge_id, "changed", args.reason))
    return {"record_id": written.id, "role": written.value, "replaces": record.id}


def challenge_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "Answer an open challenge a reviewer raised about a decision record: keep the "
                "record with a reason that names the challenge, or change the role of a third "
                "column by stating its parts again.",
                AnswerArgs,
                _answer,
                mutates=True,
            ),
            ANSWER_CHALLENGE.name,
        )
    ]


class Answered(BaseModel):
    note: str


async def challenge_fix(ctx: RunContext, ws: Workspace, findings: list[HarnessFinding]) -> set[str]:
    """Attach the findings that name a record to it, then let the agent answer each challenge
    with ``answer_challenge`` alone. Returns ``{"records"}`` when a record changed, so the next
    round reviews it again; a finding about no record stays a known risk, as before."""
    if not attach_review(ws, findings, names.ENGINE_KEY):
        return set()
    held = ledger.records(ws)
    before = review_view(held)
    task = "Answer each open challenge below with answer_challenge, then call finish.\n\n" + (
        "\n".join(
            f"- record {r.id} ({r.kind} of {r.subject}: {r.value}); challenge {c.id}: {c.issue}"
            for r, c in open_challenges(held)
        )
    )
    await run_agent(
        ctx,
        "answer-challenges",
        role="stage",
        system="You answer review challenges about your own decision records.",
        task=task,
        tools=[t for t in current_tools() if t.name == TOOL],
        finish=Finish(Answered, lambda *_: []),
        # the same share of the stage budget a contract item may spend
        limits=AgentLimits(
            max_turns=6,
            max_tokens=max(1, int(ctx.settings.item_budget_share * ctx.budget.remaining)),
        ),
    )
    return {"records"} if review_view(ledger.records(ws)) != before else set()
