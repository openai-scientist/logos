"""The question to the researcher, one flow for every Workspace kind.

The contract (``logos_agent.questions``) says whether a question may be put; this module runs it on
the Study Record: a question already answered in the Workspace is refused with its answer, a method
the agent chose is told and does not wait, and the researcher's response is one of five, each
written as a record of the Workspace (``ask.*``):

- ``choose`` or ``answer``: kept as given (``ask.resolved``);
- ``clarify``: they asked back, the agent answers then asks again (``ask.clarified``);
- ``defer``: the question stays open and the tools it ``blocks`` wait (``ask.deferred``);
- ``delegate``: the system decides: the safe default applies, the claim is lowered to exploratory
  on the question's scope only, a limitation and a question for the instructor are written.

A Workspace kind gives an ``AskPlan``: where its agent looks before it asks (``sources``), the
items a handed-over question may close (``settles``), and two hooks: ``limit`` writes the
limitation into its own core, ``after`` does what an answer means there (the data Workspace has an
answer of fact checked by its critic; the question Workspace keeps a decision at its stop). Each
kind keeps its own tool with its own arguments and words; the flow, the records and the refusals
are these, once."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from logos_agent import Option, Refused, answer_of, questions
from logos_agent.questions import Context
from logos_agent.questions import refusal as _refusal
from sqlalchemy import select

from management.workspace.models import StudyRecord
from management.workspace.record import append_record, study_reads, study_writes

ASK = "ask_researcher"
CLAIM_LOWERED = "claim.lowered"
#: What a ``delegate`` response writes: the safe default, the claim lowered on the question's
#: scope, the limitation, the question for the instructor.
DELEGATE_RECORDS = ("ask.safe_default", CLAIM_LOWERED, "ask.limitation", "ask.instructor")
DEFERRED = "ask.deferred"
RESOLVED = "ask.resolved"
CLARIFIED = "ask.clarified"
METHOD_CHOSEN = "ask.method_chosen"
#: The words of a result of the flow, besides the researcher's own.
WORDS = ("response", "answer", "chosen", "clarify", "safe_default", "blocked", "next", "method",
         "choose", "delegate", "defer")  # fmt: skip


def _text(value: Any) -> str:
    return str(value or "").strip()


@dataclass(frozen=True)
class Asked:
    """One question as the agent put it."""

    question: str
    kind: str
    context: Context
    options: list[Option]
    explanation: str
    safe_default: str
    scope: list[str] = field(default_factory=list)
    blocks: list[str] = field(default_factory=list)
    settles: list[str] = field(default_factory=list)
    default_decision: str | None = None
    follows_check: str | None = None
    #: what a Workspace kind keeps with its question (the question Workspace: its stop)
    extra: dict[str, Any] = field(default_factory=dict)

    def arguments(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "kind": self.kind,
            "context": self.context.model_dump(),
            "options": [o.model_dump() for o in self.options],
            "explanation": self.explanation,
            "safe_default": self.safe_default,
            "settles": list(self.settles),
            "default_decision": self.default_decision,
        }


@dataclass
class Answered:
    """What the flow gives back: the result's fields and words, and the objects it made."""

    response: str
    text: str
    data: dict[str, Any]
    words: list[str]
    refs: list[dict[str, Any]] = field(default_factory=list)


#: ``after(asked, answered)``: what an answer means in the Workspace; it may add to ``answered``.
After = Callable[[Asked, Answered], Awaitable[None]]
#: ``limit(asked)``: the limitation of a handed-over question, written into the Workspace's core.
Limit = Callable[[Asked], Awaitable[None]]


@dataclass(frozen=True)
class AskPlan:
    """What a Workspace kind adds to the flow."""

    sources: tuple[str, ...]
    settles: tuple[str, ...] = ()
    limit: Limit | None = None
    after: After | None = None

    def problem(self, arguments: dict[str, Any]) -> str | None:
        """The shared contract with this kind's sources and the items it may settle."""
        return questions.question_problem(arguments, sources=self.sources, settles=self.settles)


async def _decisions(app_state, workspace_id: UUID) -> list[dict[str, Any]]:
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_(("approval.requested", "approval.decided")),
            )
            .order_by(StudyRecord.seq.asc())
        )
        return [{**(r.payload or {}), "record": r.kind} for r in rows]


async def answer_given(app_state, workspace_id: UUID, question: str) -> str | None:
    """The researcher's answer (``choose`` or ``answer``) to the same question asked before in
    this Workspace, or None."""
    rows = await _decisions(app_state, workspace_id)
    asked = {
        r.get("call_id"): _text(r.get("question"))
        for r in rows
        if r["record"] == "approval.requested" and r.get("tool") == ASK
    }
    for r in reversed(rows):
        if (
            r["record"] == "approval.decided"
            and r.get("response") in ("choose", "answer")
            and asked.get(r.get("call_id")) == _text(question)
        ):
            return str(r.get("answer"))
    return None


def asks_for(app_state, workspace_id: UUID, plan: AskPlan):
    """The check of a question in this Workspace: the contract, then a question already answered
    here is refused with its answer."""

    async def check(arguments: dict[str, Any]) -> str | None:
        problem = plan.problem(arguments)
        if problem is not None:
            return problem
        given = await answer_given(app_state, workspace_id, str(arguments.get("question")))
        if given is not None:
            return _refusal(
                "already_answered", "the researcher answered this already", answer=given
            )
        return None

    return check


def waits(arguments: dict[str, Any]) -> bool:
    """A method the agent chose does not wait: the researcher is told and may change it."""
    return questions.waits(arguments)


async def open_questions(app_state, workspace_id: UUID) -> list[dict[str, Any]]:
    """The questions left for later and not answered since, each with the tools it blocks."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_((DEFERRED, RESOLVED)),
            )
            .order_by(StudyRecord.seq.asc())
        )
        found: dict[str, dict[str, Any]] = {}
        for r in rows:
            question = _text((r.payload or {}).get("question"))
            if r.kind == DEFERRED:
                found[question] = dict(r.payload or {})
            else:
                found.pop(question, None)
        return list(found.values())


def blocked_of(app_state, workspace_id: UUID):
    """Why a tool may not run now: a question it depends on was left for later."""

    async def blocked(name: str) -> str | None:
        for item in await open_questions(app_state, workspace_id):
            if name in (item.get("blocks") or []):
                return (
                    f"this waits on a question the researcher left for later: "
                    f"{item.get('question')}; do other work, or ask it again later"
                )
        return None

    return blocked


async def answered(app_state, workspace_id: UUID, answer: str) -> bool:
    """Whether the researcher answered a question of this Workspace with ``answer`` (chosen or
    in their own words)."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord).where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind == "approval.decided",
            )
        )
        return any(
            (r.payload or {}).get("tool") == ASK and (r.payload or {}).get("answer") == answer
            for r in rows
        )


def noter(context) -> Callable[..., Awaitable[None]]:
    """``note(kind, summary, **payload)``: a record of the Workspace written by its agent."""

    async def note(kind: str, summary: str, **payload: Any) -> None:
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db,
                context.workspace_id,
                kind=kind,
                payload={"summary": summary, **payload},
                actor_kind="agent",
                actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )

    return note


async def ask(context, plan: AskPlan, asked: Asked) -> Answered:
    """Put ``asked`` to the researcher and run the response, inside the agent's ``ask_researcher``
    call (the runtime waits for the answer before the call runs, unless it is a method)."""
    note = noter(context)
    problem = plan.problem(asked.arguments())
    if problem:
        raise Refused(problem)
    if asked.kind == "method":
        chosen = next(o for o in asked.options if o.recommended)
        await note(
            METHOD_CHOSEN,
            f"The agent chose the method: {chosen.label}. You may change it later.",
            question=asked.question, chosen=chosen.label, consequence=chosen.consequence,
        )  # fmt: skip
        told = "tell the researcher what you chose and why; they may change it later"
        made = Answered(
            "method", chosen.label,
            {"response": "method", "chosen": chosen.label, "next": told}, [chosen.label, told],
        )  # fmt: skip
        if plan.after is not None:
            await plan.after(asked, made)
        return made
    given = answer_of()
    if given is None:  # it did not wait: the check of this Workspace refused it
        problem = await asks_for(context.app_state, context.workspace_id, plan)(asked.arguments())
        raise Refused(problem or "the researcher gave no answer")
    response, text = given["response"], str(given.get("text") or "")
    if response == "clarify":
        again = "answer the researcher's question in plain words, then ask your question again"
        await note(CLARIFIED, f"You asked back: {text}", question=asked.question, clarify=text)
        return Answered(
            "clarify", text, {"response": "clarify", "clarify": text, "next": again},
            [text, again],
        )  # fmt: skip
    if response == "defer":
        later = "go on with other work; the blocked tools wait until the question is answered"
        await note(
            DEFERRED, f"Put off: {asked.question}", question=asked.question,
            blocks=list(asked.blocks), scope=list(asked.scope),
        )  # fmt: skip
        return Answered(
            "defer", text, {"response": "defer", "blocked": list(asked.blocks), "next": later},
            [*asked.blocks, later],
        )  # fmt: skip
    await note(
        RESOLVED, f"Answered: {asked.question}", question=asked.question, response=response,
        **({"follows_check": asked.follows_check} if asked.follows_check else {}),
    )  # fmt: skip
    if response == "delegate":
        await _delegated(note, plan, asked)
        made = Answered(
            "delegate", asked.safe_default,
            {"response": "delegate", "safe_default": asked.safe_default}, [asked.safe_default],
        )  # fmt: skip
    else:
        made = Answered(response, text, {"response": response, "answer": text}, [text])
    if plan.after is not None:
        await plan.after(asked, made)
    return made


async def _delegated(note, plan: AskPlan, asked: Asked) -> None:
    """The system decides: the safe default, the claim lowered on the question's scope only, a
    limitation (in the Workspace's core too, when its kind keeps one) and a question for the
    instructor."""
    question, scope = asked.question, list(asked.scope)
    await note(
        "ask.safe_default",
        f"You handed it to the system; the safe default applies: {asked.safe_default}.",
        question=question,
        safe_default=asked.safe_default,
    )
    where = ", ".join(scope) if scope else "the whole Workspace"
    await note(
        CLAIM_LOWERED,
        f"Claim lowered to exploratory on: {where}.",
        question=question,
        claim="exploratory",
        scope=scope,
    )
    if plan.limit is not None:
        await plan.limit(asked)
    await note("ask.limitation", f"Limitation: unknown {question}", question=question, scope=scope)
    await note("ask.instructor", f"Question for the instructor: {question}", question=question)
