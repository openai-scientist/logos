"""The researcher's answer of fact, checked by the independent critic: one flow for every kind.

An answer of fact (``ask``: the kind ``fact``, chosen or in the researcher's own words) goes to the
critic, on another model than the assistant, in the background: the turn does not wait. The critic
reads what the kind lets it read (``Checker.tools``) and ends with one conclusion
(``critic_conclude``): the answer is contradicted or consistent, each with evidence the kind's
code finds to hold (``Checker.holds``), or what it read does not settle it. Only a conclusion
says how the answer stands: a critic that ends without one, or whose evidence does not hold, or
whose run fails, leaves the answer not checked, never "no contradiction". The answer itself is
never changed: the agent is told each contradiction before its next model call (``open_text``)
and asks again, showing the evidence. With no critic model, or the assistant's own, nothing is
checked and the record says so.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict
from uuid import UUID, uuid4

from logos_agent import (
    Refused,
    Result,
    Role,
    Runtime,
    ToolSpec,
    tool,
)
from logos_agent.events import NOT_INDEPENDENT
from sqlalchemy import select

from management.workspace.ask import RESOLVED
from management.workspace.evidence import (
    ANSWER_CHECK_FAILED,
    ANSWER_CHECKED,
    ANSWER_CHECKING,
    ANSWER_CONTRADICTION,
    ANSWER_UNCHECKED,
    ANSWER_UNSETTLED,
)
from management.workspace.model_errors import ended
from management.workspace.models import StudyRecord
from management.workspace.record import (
    Actor,
    append_record,
    caused_by,
    study_reads,
    study_writes,
    work_of,
)

logger = logging.getLogger(__name__)

#: the records that end a check
ENDS = (ANSWER_CHECKED, ANSWER_CONTRADICTION, ANSWER_UNSETTLED, ANSWER_CHECK_FAILED)
#: the critic's three conclusions
Verdict = Literal["contradicts", "consistent", "insufficient"]


class Cited(TypedDict):
    """A source and the words of it, copied; no words for a finding."""

    ref: str
    quote: str


@dataclass(frozen=True)
class Checker:
    """What a kind lets the critic read to check an answer, and the evidence its code accepts."""

    #: what the critic checks the answer against, named with its tools
    against: str
    #: the evidence a contradiction cites
    evidence: str
    #: ``tools(context, actor)``: the critic's reading tools
    tools: Callable[[Any, Actor], list[ToolSpec]]
    #: ``holds(context, actor, items)``: raises ``Refused`` naming an item that does not hold
    holds: Callable[[Any, Actor, list[Any]], Awaitable[None]]

    def instructions(self) -> str:
        return (
            "You are the independent critic of a study, on another model than the assistant. The "
            "researcher answered a question of fact. Check the answer against "
            f"{self.against}. End with one call of critic_conclude: contradicts (what "
            "contradicts the answer), consistent (what supports it) or insufficient (what you "
            f"read does not settle it: say what is missing). Contradicts and consistent cite "
            f"their evidence ({self.evidence}); code checks each item, so quote word for word. "
            "An answer contradicts only a source that says otherwise: both cannot be true. They "
            "were asked because the sources do not say, so what goes beyond them is insufficient, "
            "and their own word on their own practice needs no document. What they ask for or want "
            "is no fact to check. You never change the answer."
        )


def plain(text: str) -> str:
    """Text compared as a reader would: spaces folded, case ignored."""
    return " ".join(str(text).split()).casefold()


async def check(
    context, checker: Checker, *, question: str, answer: str, seen: str, check_id: str | None = None
) -> dict[str, Any] | None:
    """Run the critic on one answer: its conclusion (``verdict``, ``text``, ``evidence``, the
    evidence checked by code); or, with none, ``refused`` (why each conclusion it tried was
    refused), ``said`` (its last words) and ``status`` of its run: the answer was not checked.
    None with no independent critic: the record says the answer was not checked."""
    from management.workspace.configuration import critic_of
    from management.workspace.turns import (
        StudyRecordPort,
        WorkspaceContext,
        budget_of,
    )

    critic = await critic_of(context.app_state, context.workspace_id)
    model, name = critic.model, critic.name
    if model is None or name == context.model:
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=ANSWER_UNCHECKED,
                payload={"summary": f"The answer was not checked: {NOT_INDEPENDENT}.",
                         "question": question, "limitation": NOT_INDEPENDENT},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        return None
    mine = WorkspaceContext(
        app_state=context.app_state, workspace_id=context.workspace_id,
        study_id=context.study_id, kind=context.kind, user_id=context.user_id,
        role=str(Role.CRITIC), model=name, scope=context.scope,
        min_cell=context.min_cell,
    )  # fmt: skip
    actor = Actor("agent", context.user_id, f"critic:{name}")
    concluded: dict[str, Any] = {}
    refused: list[str] = []

    @tool(
        reads_outcome=False, changes_data=False, decision=False, words=["recorded", "verdict"],
        title="Conclude the check of an answer", ends_turn=True,
    )  # fmt: skip
    async def critic_conclude(
        verdict: Verdict, text: str, evidence: list[Cited] | None = None
    ) -> Result:
        """End the check with one conclusion: ``contradicts`` or ``consistent`` with the evidence
        (the items your instructions name), or ``insufficient`` with what is
        missing to settle it."""
        try:
            if concluded:
                raise Refused("the check is already concluded")
            items = [] if verdict == "insufficient" else [dict(e) for e in evidence or []]
            if verdict != "insufficient":
                if not items:
                    raise Refused(f"{verdict} needs evidence")
                await checker.holds(mine, actor, items)
        except Refused as refusal:
            refused.append(refusal.reason)
            raise
        concluded.update(verdict=verdict, text=text, evidence=items)
        if verdict == "contradicts":
            # written at once: the agent is told before its next step
            async with study_writes(context.app_state, context.workspace_id) as db:
                await append_record(
                    db, context.workspace_id, kind=ANSWER_CONTRADICTION,
                    payload={"summary": f"Critic: your answer contradicts the documents or the "
                                        f"data: {text}",
                             "question": question, "answer": answer, "text": text,
                             "evidence": items, "check_id": check_id},
                    actor_kind="agent", actor_user_id=context.user_id,
                    actor_label=f"critic:{name}",
                )  # fmt: skip
        return Result({"recorded": {"n": 1}, "verdict": verdict})

    port = StudyRecordPort(mine)
    runtime = Runtime(
        model=model,
        tools=[*checker.tools(mine, actor), critic_conclude],
        instructions=checker.instructions(),
        record=port,
        disclosure=mine.disclosure,
        role=Role.CRITIC,
        name="critic",
        model_settings=critic.settings,
        budget=budget_of(context),
    )
    outcome = await runtime.run(
        f"The question asked to the researcher: {question}\n"
        f"What the assistant saw: {seen}\n"
        f"The researcher's answer: {answer}"
    )
    # ``finished``: the critic's turn, the cause of what is recorded of its conclusion
    if concluded:
        return {**concluded, "finished": port.finished}
    # no conclusion: what it found it could not back, or it ended or stopped without one
    status, said = ended(outcome)
    return {"refused": refused, "said": said, "status": status, "finished": port.finished}


def checks_of(app_state) -> set[asyncio.Task]:
    """The checks of answers running in this process."""
    tasks = getattr(app_state, "answer_checks", None)
    if tasks is None:
        tasks = app_state.answer_checks = set()
    return tasks


async def _note(context, kind: str, summary: str, **data: Any) -> None:
    async with study_writes(context.app_state, context.workspace_id) as db:
        await append_record(
            db, context.workspace_id, kind=kind, payload={"summary": summary, **data},
            actor_kind="agent", actor_user_id=context.user_id,
            actor_label=f"critic:{data.get('critic') or context.model}",
        )  # fmt: skip


async def start(context, checker: Checker, *, question: str, answer: str, seen: str) -> str:
    """Check the answer without making the turn wait: ``checking`` once the check is recorded as
    started (``critic.answer_checking``) and runs in the background, which then records its end
    (``critic.answer_checked``, ``critic.answer_contradiction``, ``critic.answer_unsettled`` or
    ``critic.answer_check_failed``);
    ``unchecked`` when no independent critic can check it (the record says so at once)."""
    from management.workspace.configuration import critic_of

    critic = await critic_of(context.app_state, context.workspace_id)
    if critic.model is None or critic.name == context.model:
        await check(context, checker, question=question, answer=answer, seen=seen)
        return "unchecked"
    check_id = str(uuid4())
    await _note(
        context, ANSWER_CHECKING, f"The critic is checking your answer: {question}",
        question=question, answer=answer, check_id=check_id, critic=critic.name,
    )  # fmt: skip

    async def work() -> None:
        try:
            found = await check(
                context, checker, question=question, answer=answer, seen=seen, check_id=check_id
            )
        except (Exception, asyncio.CancelledError) as error:  # its message may quote data
            logger.warning("answer check failed: %s", type(error).__name__)
            await _note(
                context, ANSWER_CHECK_FAILED,
                f"The critic could not finish checking your answer: {question}. The answer "
                "stands; it is not independently critiqued.",
                question=question, check_id=check_id, error=type(error).__name__,
                limitation=NOT_INDEPENDENT,
            )  # fmt: skip
            return
        if found is None:  # no independent critic: the record already says so
            return
        with caused_by(found.pop("finished", None)):
            await _ended(context, question, check_id, found)

    task = asyncio.create_task(work(), name=work_of(context.workspace_id))
    tasks = checks_of(context.app_state)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return "checking"


async def _ended(context, question: str, check_id: str, found: dict[str, Any]) -> None:
    """Record how the critic's check of an answer ended."""
    if "verdict" not in found:
        # no conclusion: not a contradiction, and not "none found" either
        await _note(
            context, ANSWER_CHECK_FAILED,
            (f"The critic could not back what it concluded on your answer: {question}. "
             if found["refused"] else
             f"The critic ended without a conclusion on your answer: {question}. ")
            + "The answer stands; it is not independently critiqued.",
            question=question, check_id=check_id, refusals=found["refused"],
            said=found["said"], status=found["status"], limitation=NOT_INDEPENDENT,
        )  # fmt: skip
    elif found["verdict"] == "consistent":
        await _note(
            context, ANSWER_CHECKED,
            f"The critic checked your answer and found it consistent with what it read: "
            f"{question}",
            question=question, check_id=check_id, text=found["text"],
            evidence=found["evidence"],
        )  # fmt: skip
    elif found["verdict"] == "insufficient":
        await _note(
            context, ANSWER_UNSETTLED,
            f"The critic found nothing that settles your answer: {question}. The answer "
            f"stands as yours. Missing: {found['text']}",
            question=question, check_id=check_id, text=found["text"],
            limitation=NOT_INDEPENDENT,
        )  # fmt: skip


def told(state: str) -> str:
    """What the agent does once an answer went to the check."""
    if state == "checking":
        return (
            "the independent critic checks this answer in the background; go on with the work. "
            "If it finds the answer at odds with the documents or the data, your instructions "
            "will say so before your next step"
        )
    return "no independent critic could check this answer; it stands as given"


async def open_text(app_state, workspace_id: UUID) -> str | None:
    """What the agent is told of the checks of the researcher's answers, read by code from the
    record before each model call: the checks still running, and each contradiction the
    researcher was not asked about again since (an answered question that ``follows_check`` it
    closes it). None when nothing is open."""
    async with study_reads(app_state, workspace_id) as db:
        rows = list(
            await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind.in_([ANSWER_CHECKING, *ENDS, RESOLVED]),
                )
                .order_by(StudyRecord.seq.asc())
            )
        )
    ended = {(r.payload or {}).get("check_id") for r in rows if r.kind in ENDS}
    running = [
        r.payload
        for r in rows
        if r.kind == ANSWER_CHECKING and (r.payload or {}).get("check_id") not in ended
    ]
    followed = {(r.payload or {}).get("follows_check") for r in rows if r.kind == RESOLVED}
    # an answer given after the critic's evidence was shown stands: a contradiction found on it
    # is carried as a limitation, never asked about a third time
    again = {
        ((r.payload or {}).get("question"), (r.payload or {}).get("answer"))
        for r in rows
        if r.kind == RESOLVED and (r.payload or {}).get("follows_check")
    }
    contradictions = [
        r.payload or {}
        for r in rows
        if r.kind == ANSWER_CONTRADICTION and (r.payload or {}).get("check_id") not in followed
    ]
    open_ones = [p for p in contradictions if (p.get("question"), p.get("answer")) not in again]
    standing = [p for p in contradictions if (p.get("question"), p.get("answer")) in again]
    if not running and not open_ones and not standing:
        return None
    lines = ["## The critic's checks of the researcher's answers (read by code from the record)"]
    lines += [f'- still checking: "{p.get("question")}"' for p in running]
    for p in open_ones:
        evidence = "; ".join(
            str(e.get("ref")) + (f' ("{e["quote"]}")' if e.get("quote") else "")
            for e in p.get("evidence") or []
        )
        lines.append(
            f'- contradiction on "{p.get("question")}" '
            f'(the researcher answered "{p.get("answer")}"): {p.get("text")}.'
            f" Evidence: {evidence}. The critic can be wrong: read its quote beside the answer. "
            "Where both can be true, there is nothing to ask and no limitation. Where they "
            "cannot, and it matters to the result, a question that puts it to the researcher "
            f'takes follows_check="{p.get("check_id")}", or carry it as a limitation. Never '
            "change their answer yourself."
        )
    for p in standing:
        lines.append(
            f'- the researcher answered "{p.get("answer")}" to "{p.get("question")}" after '
            f"seeing the critic's evidence; the critic still finds: {p.get('text')}. The answer "
            "stands as theirs: do not ask it again. Carry this as a limitation only where the "
            "two cannot both be true."
        )
    return "\n".join(lines)
