"""The one door to what is known of a study (``logos_data.statements``): written as records of the
Workspace where it was said, read for the whole project."""

from __future__ import annotations

from dataclasses import asdict, fields
from typing import Any
from uuid import UUID

from logos_data.statements import (
    AFTER_OUTCOME,
    BEFORE_OUTCOME,
    STUDY,
    Aspect,
    Standing,
    Statement,
    in_words,
    standing,
)
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record

STATED = "fact.stated"
#: the records that may hold a person's words, and how an assistant names one of them
WORDS = ("turn.started", "ask.resolved", "approval.decided")
RECORD, ANSWER = "record:", "answer:"
#: what every tool that settles something says of naming the record
NAME_IT = (
    "where they said it: record:<Workspace>:<number> as the settled lines give it, "
    "answer:<call_id>, or your question word for word. Left out, it is kept as your assumption"
)
_FIELDS = {f.name for f in fields(Statement)} - {"id"}


def their_words(row: StudyRecord) -> str | None:
    """What a person said in a record, whole; None when it holds no words of theirs. The records
    of a turn are written by the assistant, so its kind says whose words it holds, not its actor."""
    p = row.payload or {}
    if row.kind == "turn.started" and p.get("role") == "assistant":
        return p.get("said") or None
    if row.kind == "ask.resolved":
        return p.get("answer") or None
    if row.kind == "approval.decided":
        return p.get("answer") or p.get("reason") or None
    return None


async def said_in(db: AsyncSession, workspace: Workspace, named: str) -> UUID | None:
    """The record that holds the words of a person an assistant ``named`` (``NAME_IT``), its own
    Workspace's first and the latest first; None where it names none, or more than one."""
    named = " ".join(named.split())
    here = StudyRecord.workspace_id == workspace.id
    rows = await db.execute(
        select(StudyRecord, Workspace.kind)
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(StudyRecord.study_id == workspace.project_id, StudyRecord.kind.in_(WORDS))
        .order_by(here.desc(), StudyRecord.created_at.desc(), StudyRecord.seq.desc())
        .execution_options(include_all_runs=True)
    )
    held = [(row, kind) for row, kind in rows if their_words(row)]
    if named.startswith(RECORD):
        kind, _, number = named.removeprefix(RECORD).rpartition(":")
        found = [row for row, of in held if str(row.seq) == number.strip()
                 and (of == kind if kind else row.workspace_id == workspace.id)]  # fmt: skip
        return found[0].id if len(found) == 1 else None  # one number, two Workspaces: neither
    if named.startswith(ANSWER):
        call = named.removeprefix(ANSWER)
        return next((r.id for r, _ in held if r.payload.get("call_id") == call), None)
    asked = (r.id for r, _ in held if named == " ".join(str(r.payload.get("question")).split()))
    return next(asked, None) if named else None


def _summary(made: Statement) -> str:
    who = {"said": "the researcher said so",
           "sourced": f"the assistant read it from this quote of a source: “{made.words}”",
           "assumed": "the assistant took it so", "not_known": "asked, not known"}  # fmt: skip
    subject = "" if made.subject == STUDY else f"{made.subject}: "
    return f"{subject}{in_words(made)} ({who[made.status]})."


async def state(
    db: AsyncSession,
    workspace_id: UUID,
    actor: Actor,
    subject: str,
    aspect: Aspect,
    value: Any,
    *,
    record: UUID | None = None,
    document: tuple[str, str] | None = None,
    because: str = "",
) -> Statement:
    """Write one statement. ``record``: the record that holds the person's words, which then are
    its words; ``document``: the source and the passage, already checked to be in it. With neither
    it is an assumption, ``because`` its reason, unless a person writes it in the platform."""
    row = await db.get(StudyRecord, record) if record is not None else None
    words = their_words(row) if row is not None else None
    if row is not None and words is not None:
        status, source, by = "said", str(row.id), f"user:{row.actor_user_id}"
    elif document is not None:
        (source, words), status = document, "sourced"
        by = f"document:{source}"
    elif actor.kind == "user":
        status, source, words, by = "said", "", because, f"user:{actor.user_id}"
    else:
        status, source, words, by = "assumed", "", because, f"agent:{actor.label}"
    if value is None and status != "assumed":
        status = "not_known"
    made = Statement(subject, aspect, value, status, words, source, by)  # type: ignore[arg-type]
    kept = {k: v for k, v in asdict(made).items() if k != "id"}
    saved = await append_record(
        db, workspace_id, kind=STATED, payload={"summary": _summary(made), **kept},
        actor_kind=actor.kind, actor_user_id=actor.user_id, actor_label=actor.label,
    )  # fmt: skip
    return Statement(**kept, id=str(saved.id))


# --- studies made before the statements: read only ------------------------------------------------

_OLD_TIMING, _OLD_DECISION = "data.timinganswer", "question.decision"
_OLD_MOMENTS = {"before": BEFORE_OUTCOME, "after": AFTER_OUTCOME,
                True: BEFORE_OUTCOME, False: AFTER_OUTCOME}  # fmt: skip


def _from_old(row: StudyRecord) -> list[Statement]:
    """The statements an answer of an older study amounts to: the only reader of those kinds."""
    p = (row.payload or {}).get("data") or {}
    person = not str(p.get("by") or "").startswith("agent")
    if row.object_kind == _OLD_TIMING:
        found, aspect = {p["column"]: _OLD_MOMENTS[p["known_before"]]}, "timing"
        status = "said" if person else "sourced" if p.get("sure", True) else "assumed"
    else:
        known = p.get("known", True)
        # the assistant's reading of an answer rests on the answer; of a source, on none of theirs
        person = person or (known and bool(p.get("based_on")))
        status = "assumed" if not known else "said" if person else "sourced"
        if p.get("stop") == "timing" and p.get("choice") in _OLD_MOMENTS:
            columns = [c.strip() for c in str(p.get("subject")).split(",") if c.strip()]
            found, aspect = dict.fromkeys(columns, _OLD_MOMENTS[p["choice"]]), "timing"
        elif p.get("stop") == "sesoi" and (given := p.get("size")):
            found = {STUDY: {"amount": given["value"], "unit": given["metric"]}}
            aspect = "size_that_matters"
        else:
            return []
    by = f"user:{row.actor_user_id}" if person else str(p.get("by"))
    return [Statement(subject, aspect, value, status, str(p.get("reason") or ""), str(row.id), by,  # type: ignore[arg-type]
                      str(row.id)) for subject, value in found.items()]  # fmt: skip


# --------------------------------------------------------------------------------------------------


async def known(db: AsyncSession, project_id: UUID) -> dict[tuple[str, str], Standing]:
    """What stands in the project now. A plan keeps the copy it was made from, so a locked one
    reads the same whatever is said later."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == project_id,
            or_(
                StudyRecord.kind == STATED,
                and_(
                    StudyRecord.kind == "object.committed",
                    StudyRecord.object_kind.in_((_OLD_TIMING, _OLD_DECISION)),
                ),
            ),
        )
        .order_by(StudyRecord.created_at, StudyRecord.workspace_id, StudyRecord.seq)
        .execution_options(include_all_runs=True)
    )
    return standing(
        one
        for row in rows
        for one in (
            [Statement(**{k: row.payload[k] for k in _FIELDS}, id=str(row.id))]
            if row.kind == STATED
            else _from_old(row)
        )
    )
