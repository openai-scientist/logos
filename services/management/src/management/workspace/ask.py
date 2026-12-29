"""The question to the researcher, one flow for every Workspace kind.

The contract (``logos_agent.questions``) says whether a question may be put; this module runs it on
the Study Record: a question already answered in the Workspace is refused with its answer, a method
the agent chose is told and does not wait, and the researcher's response is one of four, each
written as a record of the Workspace (``ask.*``):

- ``choose`` (one of the options) or ``answer`` (Other, their own words): kept as given
  (``ask.resolved``). "I don't know" is an answer too: the agent decides on the evidence, under
  its own name, and says why;
- ``clarify``: they asked back, the agent answers then asks again (``ask.clarified``);
- ``defer``: the question stays open and the tools it ``blocks`` wait (``ask.deferred``).

A Workspace kind gives an ``AskPlan``: where its agent looks before it asks (``sources``), and a
hook ``after`` that does what an answer means there (the data Workspace has an answer of fact
checked by its critic; the question Workspace keeps a decision at its stop). Each kind keeps its
own tool with its own arguments and words; the flow, the records and the refusals are these,
once. Records an older flow wrote (a question handed to the system) stay readable."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from logos_agent import Option, Refused, answer_of, questions
from logos_agent.questions import Context
from logos_agent.questions import refusal as _refusal
from pydantic import ValidationError
from sqlalchemy import select

from management.workspace import show
from management.workspace.models import StudyRecord
from management.workspace.record import append_record, study_reads, study_writes

ASK = "ask_researcher"
CLAIM_LOWERED = "claim.lowered"
DEFERRED = "ask.deferred"
RESOLVED = "ask.resolved"
CLARIFIED = "ask.clarified"
METHOD_CHOSEN = "ask.method_chosen"
#: What the agent does with the researcher's own words: an answer is kept as given, and when it
#: says they do not know, the agent decides under its own name and says why.
OWN_WORDS_NEXT = (
    "the researcher answered in their own words: act on them; if they say they do not know (or the "
    "documents do not say), not knowing is not a no: decide it yourself on the evidence, as your "
    "decision, say why and what would change it, and go on"
)
#: The words of a result of the flow, besides the researcher's own.
WORDS = ("response", "answer", "chosen", "clarify", "blocked", "next", "method", "choose",
         "defer")  # fmt: skip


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
    scope: list[str] = field(default_factory=list)
    blocks: list[str] = field(default_factory=list)
    detail: str | None = None
    follows_check: str | None = None
    picture: questions.Picture | None = None
    pick: questions.Pick = "one"
    #: what a Workspace kind keeps with its question (the question Workspace: its stop)
    extra: dict[str, Any] = field(default_factory=dict)

    def arguments(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "kind": self.kind,
            "context": self.context.model_dump(),
            "options": [o.model_dump() for o in self.options],
            "explanation": self.explanation,
            "detail": self.detail,
            "picture": self.picture.model_dump() if self.picture else None,
            "pick": self.pick,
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


@dataclass(frozen=True)
class AskPlan:
    """What a Workspace kind adds to the flow."""

    sources: tuple[str, ...]
    after: After | None = None
    #: what the critic reads to check an answer of fact (``answer_check.Checker``); None: the
    #: kind's answers are not checked
    check: Any = None

    def problem(self, arguments: dict[str, Any]) -> str | None:
        """The shared contract with this kind's sources."""
        return questions.question_problem(arguments, sources=self.sources)


async def decisions(app_state, workspace_id: UUID) -> list[dict[str, Any]]:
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
    rows = await decisions(app_state, workspace_id)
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
    # a question left for later is answered outside its card: only this record holds the answer
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == RESOLVED)
            .order_by(StudyRecord.seq.desc())
        )
        for row in rows:
            p = row.payload or {}
            if p.get("was_deferred") and _text(p.get("question")) == _text(question):
                return str(p.get("answer"))
    return None


async def deferred_question(app_state, workspace_id: UUID, question: str) -> dict[str, Any] | None:
    """The arguments a question was last asked with, when it was left for later and is still
    open; None when no such question waits."""
    if not any(
        _text(item.get("question")) == _text(question)
        for item in await open_questions(app_state, workspace_id)
    ):
        return None
    for r in reversed(await decisions(app_state, workspace_id)):
        if (
            r["record"] == "approval.requested"
            and r.get("tool") == ASK
            and _text(r.get("question")) == _text(question)
        ):
            return dict(r.get("arguments") or {})
    return None


async def answer_deferred(
    app_state, workspace_id: UUID, user_id: UUID, question: str, response: str, text: str
) -> None:
    """Keep the researcher's answer to a question they had left for later: its card is gone and an
    agent that writes the question as text instead of asking it again leaves the work closed, so
    the answer is recorded without the agent. The tools the question blocks open again."""
    async with study_writes(app_state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind=RESOLVED,
            payload={"summary": f"Answered: {question}", "question": question,
                     "response": response, "answer": text, "was_deferred": True},
            actor_kind="user", actor_user_id=user_id,
        )  # fmt: skip


async def own_words(
    app_state, workspace_id: UUID, question: str
) -> tuple[str, dict[str, Any]] | None:
    """The researcher's latest answer in their own words (Other) to ``question`` in this
    Workspace, with the arguments the question was asked with; None when there is none."""
    rows = await decisions(app_state, workspace_id)
    asked = {
        r.get("call_id"): r
        for r in rows
        if r["record"] == "approval.requested" and r.get("tool") == ASK
    }
    for r in reversed(rows):
        put = asked.get(r.get("call_id"))
        if (
            r["record"] == "approval.decided"
            and r.get("response") == "answer"
            and put is not None
            and _text(put.get("question")) == _text(question)
        ):
            return str(r.get("answer") or ""), dict(put.get("arguments") or {})
    return None


def asks_for(app_state, workspace_id: UUID, plan: AskPlan):
    """The check of a question in this Workspace: the contract, then a question already answered
    here is refused with its answer."""

    async def check(arguments: dict[str, Any]) -> str | None:
        problem = plan.problem(arguments)
        if problem is not None:
            return problem
        try:
            problem = await shown_problem(arguments)
        except ValidationError as error:
            wrong = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            return _refusal("card_not_readable", f"picture or evidence is not well formed: {wrong}")
        if problem is not None:
            return problem
        given = await answer_given(app_state, workspace_id, str(arguments.get("question")))
        if given is not None:
            return _refusal(
                "already_answered", "the researcher answered this already", answer=given
            )
        return None

    async def shown_problem(arguments: dict[str, Any]) -> str | None:
        problem = await show.picture_problem(app_state, workspace_id, arguments.get("picture"))
        if problem is not None:
            return _refusal("picture_not_measured", problem)
        context = arguments.get("context")
        for one in (context.get("evidence") if isinstance(context, dict) else None) or []:
            problem = await show.evidence_problem(app_state, workspace_id, one)
            if problem is not None:
                return _refusal("evidence_not_recorded", problem)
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


#: What the model is told when it ends a turn after the researcher asked back, not asking again.
ASK_AGAIN = (
    "The researcher asked back about your question: {question}. Answer them and ask your question "
    "again now with ask_researcher, in new words; do not end the turn before."
)


async def asked_back(app_state, workspace_id: UUID) -> str | None:
    """The question the researcher last asked back about, when no question was put to them since;
    None otherwise."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_((CLARIFIED, "approval.requested")),
            )
            .order_by(StudyRecord.seq.asc())
        )
        open_: str | None = None
        for r in rows:
            if r.kind == CLARIFIED:
                open_ = _text((r.payload or {}).get("question"))
            elif (r.payload or {}).get("tool") == ASK:
                open_ = None
        return open_


def with_asked_back(app_state, workspace_id: UUID, settle=None):
    """The settle hook of a turn: a question asked back and not asked again comes first, then
    ``settle`` (what the Workspace kind adds), if any."""

    async def check() -> str | None:
        question = await asked_back(app_state, workspace_id)
        if question:
            return ASK_AGAIN.format(question=question)
        if settle is None:
            return None
        told = settle()
        return await told if inspect.isawaitable(told) else told

    return check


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
        again = "answer the researcher's question, then ask your question again"
        await note(CLARIFIED, f"You asked back: {text}", question=asked.question, clarify=text)
        return Answered(
            "clarify", text, {"response": "clarify", "clarify": text, "next": again},
            [text, again],
        )  # fmt: skip
    if response == "defer":
        later = (
            "go on now with other work, your other questions included; the blocked tools wait "
            "until the question is answered"
        )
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
        answer=text,
        **({"follows_check": asked.follows_check} if asked.follows_check else {}),
    )  # fmt: skip
    data: dict[str, Any] = {"response": response, "answer": text}
    words = [text]
    if response == "answer":
        data["next"] = OWN_WORDS_NEXT
        words.append(OWN_WORDS_NEXT)
    made = Answered(response, text, data, words)
    if plan.after is not None:
        await plan.after(asked, made)
    if plan.check is not None and asked.kind == "fact":
        from management.workspace import answer_check  # it imports this module

        state = await answer_check.start(
            context, plan.check, question=asked.question, answer=text, seen=asked.context.seen
        )
        later = answer_check.told(state)
        # the researcher's own words keep what the agent does with them, the check comes after
        given = made.data.get("next")
        made.data |= {"check": state, "next": f"{given}; {later}" if given else later}
        made.words += [state, made.data["next"]]
    return made
