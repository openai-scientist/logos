"""The deciding agent answers each open challenge on its records before the researcher is asked
to commit them.

A challenge is a confirmed review finding or an earlier judgment attached to the record it bears
on (``decisions.attach_findings``, ``decisions.attach_refutation``). The agent answers each one
with ``answer_challenge``:

- ``change``: the record in force is no longer the challenged one. The agent changed it with the
  stage's own tools before it answers, or, for the role of a third column, states the parts again
  and code derives the role. Every write goes through ``decisions.record``, so an agent never
  overrules a researcher's record (S4).
- ``keep``: the record stands. The answer quotes the fact of the challenge it rejects, which code
  finds in the challenge's words, and says why that fact does not hold or does not bear on it.
- ``limit``: the fact holds but does not change the value; the record stands with that fact as a
  stated limit. The answer quotes the fact it accepts, the same way, and states the limit.

The state follows the record in force: a challenge on a record that is no longer in force is
``changed``, whether or not the agent said so (``decisions.follow_changes``). A limit is stored
as ``kept`` with its words. The question that follows lists every challenge with its state
(``challenge_entries``); one the budget left open shows as unanswered. Answering is an order of
steps, never a gate."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    Decision,
    RoleParts,
    in_force,
    parts_words,
    role_of,
)
from logos_contract.words import DECISION_KIND_WORDS
from pydantic import BaseModel, Field

from logos_engine import decisions
from logos_engine.agent import AgentLimits, Finish, Tool, run_agent
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace

TOOL = "answer_challenge"
#: The fewest words of the fact a keep quotes from the challenge.
MIN_FACT_WORDS = 3
#: The turns of the answering agent: a base, and two for each open challenge, up to a cap.
_BASE_TURNS, _TURNS_EACH, _MAX_TURNS = 3, 2, 16
_ISSUE_SHOWN = 220
#: What follows a challenge line cut after a sentence: the card holds the whole text.
FULL_IN_CARD = "(see the full text in the card)"
_VERB = {"keep": "reject", "limit": "accept"}
_LEAD = {"keep": "Rejects", "limit": "Holds as a limit:"}


class AnswerArgs(BaseModel):
    record_id: str = Field(description="The id of the challenged record.")
    challenge_id: str = Field(description="The id of the challenge you answer.")
    answer: Literal["keep", "change", "limit"] = Field(
        description="change: you changed the record with your tools (or state new parts of the "
        "role of a third column here); keep: the challenge is wrong and the record stands, for "
        "the reason you give; limit: the challenge is right but does not change the value, and "
        "the record stands with it as a stated limit."
    )
    fact: str = Field(
        default="",
        description="With keep: the fact of the challenge you reject; with limit: the fact you "
        f"accept. Copied word for word from its text (at least {MIN_FACT_WORDS} words).",
    )
    reason: str = Field(
        min_length=20,
        description="Why: with keep, why that fact does not hold or does not bear on the record; "
        "with change, what you changed and why.",
    )
    parts: RoleParts | None = Field(
        default=None,
        description="With change, for the role of a third column only: its parts, each with its "
        "sentence; code derives the role from them.",
    )


def _normal(text: str) -> str:
    return " ".join(re.sub(r"[“”\"'`]", "", text).lower().split()).strip(" .")


def _put(ws: Workspace, held: Sequence[Decision]) -> None:
    ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)


def opened(records: Sequence[Decision], stage: str) -> list[tuple[Decision, Any]]:
    """The open challenges the stage raised, each with its record."""
    return [(r, c) for r, c in decisions.open_challenges(records) if c.stage == stage]


def answer_tool(ws: Workspace, stage: str, changers: Sequence[str] = ()) -> Tool[AnswerArgs]:
    """The tool that answers one open challenge the stage raised (see the module). ``changers``:
    the names of the stage's tools that change a record, named when a change has not happened."""
    how = f"with one of {', '.join(changers)}" if changers else "with your tools"

    def run(ctx: Any, args: AnswerArgs) -> dict[str, Any]:
        held = decisions.of_workspace(ws)
        found = {(r.id, c.id): (r, c) for r, c in opened(held, stage)}
        if (args.record_id, args.challenge_id) not in found:
            listed = ", ".join(f"{r} / {c}" for r, c in found) or "none"
            return {
                "error": f"no open challenge {args.challenge_id} on {args.record_id}; "
                f"open: {listed}"
            }
        record, raised = found[(args.record_id, args.challenge_id)]
        if args.answer in ("keep", "limit"):
            fact = _normal(args.fact)
            if len(fact.split()) < MIN_FACT_WORDS or fact not in _normal(raised.issue):
                return {
                    "error": f"quote the fact of the challenge you {_VERB[args.answer]}, word "
                    f"for word from its text, at least {MIN_FACT_WORDS} words: {raised.issue}"
                }
            words = f'{_LEAD[args.answer]} "{args.fact.strip()}": {args.reason.strip()}'
            _put(ws, decisions.answer(held, record.id, raised.id, "kept", words))
            return {"record_id": record.id, "kept": True}
        if args.parts is not None:
            if record.kind != COVARIATE_ROLE:
                return {
                    "error": "parts change only the role of a third column; change this "
                    "record with your tools, then answer change"
                }
            try:
                decisions.note(
                    ws,
                    kind=COVARIATE_ROLE,
                    subject=record.subject,
                    value=role_of(args.parts),
                    by="agent",
                    stage=stage,
                    reason=parts_words(args.parts),
                    evidence_refs=record.evidence_refs,
                    parts=args.parts,
                )
            except decisions.DecisionRefused as refused:
                return {"error": f"the record may not change: {refused}; keep it with your reason"}
            held = decisions.of_workspace(ws)
        current = in_force(held, record.kind, record.subject)
        if current is None or current.id == record.id:
            return {
                "error": f"the record in force did not change; to change it, call a tool that "
                f"changes it ({how}): code then marks the challenge changed. If it should "
                "not change, answer keep or limit."
            }
        _put(ws, decisions.answer(held, record.id, raised.id, "changed", args.reason))
        return {"record_id": current.id, "value": current.value, "replaces": record.id}

    return Tool(
        TOOL,
        "Answer an open challenge on one of your decision records: keep the record, quoting the "
        "fact of the challenge you reject and saying why, or change it and say what changed.",
        AnswerArgs,
        run,
        mutates=True,
        memo=False,
    )


class Answered(BaseModel):
    note: str


def _task(pending: Sequence[tuple[Decision, Any]]) -> str:
    return (
        "Each record below carries a challenge: a reviewer's finding or an earlier judgment. For "
        "each one, check every fact it states against the sources you can read (a quoted "
        "passage may not say what the challenge claims; a hedged one may still be true), then "
        "decide whether it is right. If it is and the value should change, change the record "
        "with your tools (code then marks the challenge changed), or answer change with parts "
        "for the role of a third column. If it is right but does not change the value, answer "
        "limit, quoting the fact you accept and stating the limit. If it is not, answer keep, "
        "quoting the fact you reject and saying why it does not hold. Then call finish.\n\n"
        + "\n".join(
            f"- record {r.id} ({r.kind} of {r.subject}: {r.value!r}, by {r.by}, {r.status}; "
            f"reason: {r.reason or 'none'}); challenge {c.id}: {c.issue}"
            for r, c in pending
        )
    )


async def answer_challenges(
    ctx: RunContext,
    ws: Workspace,
    stage: str,
    system: str,
    tools: Sequence[Tool[Any]] = (),
) -> bool:
    """Let the stage's agent answer every open challenge the stage raised, with
    ``answer_challenge`` and ``tools`` (the stage's own, to change a record). True when a record
    changed. A challenge the budget leaves open stays open on its record."""
    held = decisions.of_workspace(ws)
    settled = decisions.follow_changes(held)
    if settled != held:
        _put(ws, settled)
    pending = opened(settled, stage)
    if not pending:
        return False
    own = [t for t in tools if t.name != TOOL]
    await run_agent(
        ctx,
        "answer-challenges",
        role="stage",
        system=f"{system}\n\nYou now answer challenges to your own decision records.",
        task=_task(pending),
        tools=[answer_tool(ws, stage, [t.name for t in own if t.mutates]), *own],
        finish=Finish(Answered, lambda *_: []),
        # the same share of the stage budget a contract item may spend
        limits=AgentLimits(
            max_turns=min(_BASE_TURNS + _TURNS_EACH * len(pending), _MAX_TURNS),
            max_tokens=max(1, int(ctx.settings.item_budget_share * ctx.budget.remaining)),
        ),
    )
    asked = {c.id for _, c in pending}
    held = decisions.of_workspace(ws)
    after = decisions.follow_changes(held)
    if after != held:
        _put(ws, after)
    return any(c.id in asked and c.state == "changed" for r in after for c in r.challenges)


def _sentences(text: str, limit: int = _ISSUE_SHOWN) -> str:
    """``text`` cut after a whole sentence: as many sentences as fit in ``limit`` characters, and
    at least the first, with ``FULL_IN_CARD`` after a cut. Never cut inside a sentence."""
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", line)]
    fit = [e for e in ends if e <= limit]
    end = fit[-1] if fit else (ends[0] if ends else len(line))
    return line if end >= len(line) else f"{line[:end].rstrip()} {FULL_IN_CARD}"


def _about(record: Decision) -> str:
    """What a record decides, in words a researcher reads."""
    if record.kind == COVARIATE_ROLE and ":" in record.subject and "->" in record.subject:
        pair, column = record.subject.split(":", 1)
        exposure, outcome = pair.split("->", 1)
        return f"what {column} is to {exposure} and {outcome}"
    if record.kind == COLUMN_TIME:
        return f"when {record.subject} was recorded"
    if record.kind in DECISION_KIND_WORDS:
        return DECISION_KIND_WORDS[record.kind].format(subject=record.subject)
    return f"the {record.kind.replace('_', ' ')} of {record.subject}"


def _outcome(records: Sequence[Decision], record: Decision, raised: Any) -> str:
    """What became of a challenge, from the records as they stand: a researcher's record that
    settles the subject, an open challenge, a record kept, or a change, told apart from a record
    restated with the same value."""
    now = in_force(records, record.kind, record.subject)
    held = decisions.value_words(record.value, record.kind)
    if now is not None and now.by == "researcher" and now.id != record.id:
        return f"Settled by your answer: {decisions.value_words(now.value, now.kind)}."
    if raised.state == "open":
        return "The agent has not answered it yet."
    if held.startswith("{"):
        held = "its record"  # a stored dict is a code term, not words for the researcher
    if raised.state == "kept":
        return f"The agent kept: {held}."
    if now is not None and now.value == record.value:
        return f"The agent restated its reasons and kept: {held}."
    if now:
        return f"The agent changed it to: {decisions.value_words(now.value, now.kind)}."
    return "The agent changed it."


def challenge_entries(records: Sequence[Decision], stage: str) -> list[tuple[bool, str]]:
    """Each challenge the stage raised: what the record decides, the challenge, what became of
    it and the agent's words, for the question that commits the records. Plain words; the state
    is said from the records, so a label never says the opposite of the answer. The first entry
    is the opening line; each other entry says whether its challenge is settled (the agent
    changed the record) or still stands (open, or kept as a limit or a rejection)."""
    found = [(r, c) for r in records for c in r.challenges if c.stage == stage]
    if not found:
        return []
    lines = [(True, "Points the review raised on the decisions, and what became of each:")]
    for r, c in found:
        # A limit the agent holds is a kept challenge, and a kept challenge has no mark that
        # tells a limit from a rejection, so no kept line is cut.
        whole = c.state == "kept"
        issue = " ".join(c.issue.split()) if whole else _sentences(c.issue)
        line = f"- On {_about(r)}: {issue} {_outcome(records, r, c)}"
        if c.answer and c.state != "open":
            line += f" {' '.join(c.answer.split()) if whole else _sentences(c.answer)}"
        lines.append((c.state == "changed", line))
    return lines
