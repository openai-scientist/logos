"""The researcher's answer of fact, checked by the independent critic: one flow for every kind.

An answer of fact (``ask``: the kind ``fact``, chosen or in the researcher's own words) goes to the
critic, on another model than the assistant, in the background: the turn does not wait. The critic
reads what the kind lets it read (``Checker.tools``) and reports a contradiction only with evidence
the kind's code finds to hold (``Checker.holds``). The answer itself is never changed: the agent is
told each contradiction before its next model call (``open_text``) and asks again, showing the
evidence. With no critic model, or the assistant's own, nothing is checked and the record says so.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from logos_agent import (
    CellDisclosure,
    Mode,
    OpenDisclosure,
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
)
from management.workspace.models import StudyRecord
from management.workspace.record import Actor, append_record, study_reads, study_writes

logger = logging.getLogger(__name__)

#: the records that end a check
ENDS = (ANSWER_CHECKED, ANSWER_CONTRADICTION, ANSWER_CHECK_FAILED)


@dataclass(frozen=True)
class Checker:
    """What a kind lets the critic read to check an answer, and the evidence its code accepts."""

    #: what the critic checks the answer against, named with its tools
    against: str
    #: the evidence a contradiction cites, as a JSON list
    evidence: str
    #: ``tools(context, actor)``: the critic's reading tools
    tools: Callable[[Any, Actor], list[ToolSpec]]
    #: ``holds(context, actor, items)``: raises ``Refused`` naming an item that does not hold
    holds: Callable[[Any, Actor, list[Any]], Awaitable[None]]

    def instructions(self) -> str:
        return (
            "You are the independent critic of a study, on another model than the assistant. The "
            "researcher answered a question of fact. Check the answer against "
            f"{self.against}. When they contradict it, report it once with "
            "critic_report_contradiction: what contradicts the answer and the evidence "
            f"({self.evidence}). When nothing contradicts it, say so in one sentence. You never "
            "change the answer."
        )


def plain(text: str) -> str:
    """Text compared as a reader would: spaces folded, case ignored."""
    return " ".join(str(text).split()).casefold()


async def check(
    context, checker: Checker, *, question: str, answer: str, seen: str, check_id: str | None = None
) -> dict[str, Any] | None:
    """Run the critic on one answer: the contradiction it recorded (``text``, ``evidence``); or,
    when every report it made was refused or its turn did not end ``done``, ``refused`` (the
    reasons), ``said`` (its last words) and ``status``: the answer was not checked; or None
    when it ended and reported nothing. With no independent critic the record says the answer
    was not checked."""
    from management.workspace.turns import (
        OPEN,
        StudyRecordPort,
        WorkspaceContext,
        critic_for,
        model_name,
        settings_for,
    )

    model = critic_for(context.app_state)
    name = None if model is None else model_name(model)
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
    )  # fmt: skip
    actor = Actor("agent", context.user_id, f"critic:{name}")
    found: dict[str, Any] = {}
    refused: list[str] = []

    @tool(
        reads_outcome=False, changes_data=False, decision=False, words=["recorded"],
        title="Report a contradicting answer",
    )  # fmt: skip
    async def critic_report_contradiction(text: str, evidence_json: str) -> Result:
        """Report what contradicts the researcher's answer, with its evidence: a JSON list of
        the items your instructions name."""
        try:
            try:
                items = json.loads(evidence_json or "[]")
            except ValueError as error:
                raise Refused("evidence_json is JSON") from error
            if not isinstance(items, list) or not items:
                raise Refused("a contradiction needs evidence")
            await checker.holds(mine, actor, items)
        except Refused as refusal:
            refused.append(refusal.reason)
            raise
        found.update(text=text, evidence=items)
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
        return Result({"recorded": {"n": 1}})

    runtime = Runtime(
        model=model,
        tools=[*checker.tools(mine, actor), critic_report_contradiction],
        instructions=checker.instructions(),
        record=StudyRecordPort(mine),
        disclosure=OpenDisclosure() if context.scope == OPEN else CellDisclosure(),
        mode=Mode.TOGETHER,
        role=Role.CRITIC,
        name="critic",
        model_settings=settings_for(context.app_state, Role.CRITIC),
    )
    outcome = await runtime.run(
        f"The question asked to the researcher: {question}\n"
        f"What the assistant saw: {seen}\n"
        f"The researcher's answer: {answer}"
    )
    if not found and (refused or outcome.status != "done"):
        # it found something it could not back, or it stopped before it said: not checked
        return {"refused": refused, "said": outcome.output or "", "status": outcome.status}
    return found or None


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
    (``critic.answer_checked``, ``critic.answer_contradiction`` or ``critic.answer_check_failed``);
    ``unchecked`` when no independent critic can check it (the record says so at once)."""
    from management.workspace.turns import critic_for, model_name

    model = critic_for(context.app_state)
    if model is None or model_name(model) == context.model:
        await check(context, checker, question=question, answer=answer, seen=seen)
        return "unchecked"
    check_id = str(uuid4())
    await _note(
        context, ANSWER_CHECKING, f"The critic is checking your answer: {question}",
        question=question, answer=answer, check_id=check_id, critic=model_name(model),
    )  # fmt: skip

    async def work() -> None:
        try:
            found = await check(
                context, checker, question=question, answer=answer, seen=seen, check_id=check_id
            )
        except Exception as error:  # the message may quote data: only its type is kept
            logger.warning("answer check failed: %s", type(error).__name__)
            await _note(
                context, ANSWER_CHECK_FAILED,
                f"The critic could not finish checking your answer: {question}. The answer "
                "stands; it is not independently critiqued.",
                question=question, check_id=check_id, error=type(error).__name__,
                limitation=NOT_INDEPENDENT,
            )  # fmt: skip
            return
        if found is not None and "refused" in found:
            # it found something it could not back: not a contradiction, and not "none found"
            await _note(
                context, ANSWER_CHECK_FAILED,
                (f"The critic could not back what it found against your answer: {question}. "
                 if found["refused"] else
                 f"The critic stopped before it finished checking your answer: {question}. ")
                + "The answer stands; it is not independently critiqued.",
                question=question, check_id=check_id, refusals=found["refused"],
                said=found["said"], status=found["status"], limitation=NOT_INDEPENDENT,
            )  # fmt: skip
            return
        if found is None:
            await _note(
                context, ANSWER_CHECKED,
                f"The critic checked your answer and found no contradiction: {question}",
                question=question, check_id=check_id,
            )  # fmt: skip

    task = asyncio.create_task(work())
    tasks = checks_of(context.app_state)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return "checking"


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
    open_ones = [
        r.payload
        for r in rows
        if r.kind == ANSWER_CONTRADICTION and (r.payload or {}).get("check_id") not in followed
    ]
    if not running and not open_ones:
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
            f" Evidence: {evidence}. Ask the researcher again about the context, in plain words, "
            f'showing this evidence, with follows_check="{p.get("check_id")}"; never change '
            "their answer yourself."
        )
    return "\n".join(lines)
