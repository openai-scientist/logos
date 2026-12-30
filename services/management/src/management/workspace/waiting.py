"""Who the study waits for, in one line, worked out by code from the record.

The assistant said "no further decision is needed from you" while only the person could unblock the
plan, and one tap 46 minutes later did. So the line never comes from a model: ``you`` (with what
answers it, always something the person can act on now), ``me`` (what runs, and what comes next)
or ``nobody``. A kind adds what only it knows (``WorkspaceKind.stands``)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from logos_agent import Role
from sqlalchemy import or_, select

from management.workspace import continuity, kinds, requests, runs
from management.workspace.ask import left_open
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import study_reads
from management.workspace.review import background_of
from management.workspace.turns import turns_of

#: from here a wait says which work takes the time and why
LONG = timedelta(minutes=3)
KINDS = (
    "turn.started", "turn.finished", "tool.started", "tool.finished", "message.done",
    "approval.requested", "approval.decided", "job.queued", "job.finished", "job.failed",
    "ask.deferred", "ask.resolved",
)  # fmt: skip


@dataclass
class Stand:
    """Who is waited for. ``answer``: what the person can act on, each with ``by``: ``card`` (a
    question or an approval in the conversation), ``screen`` (a part of the Workspace's page) or
    ``message`` (words to the assistant)."""

    on: Literal["you", "me", "nobody"]
    what: str
    next: str | None = None
    why: str | None = None
    since: datetime | str | None = None
    answer: list[dict[str, Any]] = field(default_factory=list)

    def item(self, now: datetime) -> dict[str, Any]:
        since = datetime.fromisoformat(self.since) if isinstance(self.since, str) else self.since
        if since is not None and since.tzinfo is None:
            since = since.replace(tzinfo=UTC)
        waited = None if since is None else now - since
        long = self.on == "me" and waited is not None and waited >= LONG
        line = {"you": "Waiting for you: ", "me": "Waiting for me: ", "nobody": ""}[self.on]
        line += self.what.rstrip(".") + "."
        if long:
            line += f" It has taken {int(waited.total_seconds() // 60)} minutes so far"
            line += f": {self.why.rstrip('.')}." if self.why else "."
        if self.next:
            line += f" Next: {self.next.rstrip('.')}."
        return {
            "on": self.on,
            "line": line,
            "what": self.what,
            "why": self.why,
            "next": self.next,
            "since": None if since is None else since.isoformat(),
            "long": long,
            "answer": self.answer,
        }


def _at(row: Any) -> datetime:
    return row.created_at if row.created_at.tzinfo else row.created_at.replace(tzinfo=UTC)


def cards(rows: Iterable[Any], session: Any) -> list[Any]:
    """The calls of the session's turn that were put to the person and not decided."""
    mine = [r for r in rows if r.payload.get("turn_id") == session.turn_id]
    decided = {r.payload.get("call_id") for r in mine if r.kind == "approval.decided"}
    return [
        r for r in mine
        if r.kind == "approval.requested" and r.payload.get("call_id") not in decided
    ]  # fmt: skip


def on_cards(rows: Sequence[Any], sessions: Iterable[Any], then: str | None) -> Stand | None:
    """The person holds a card: a question, a change to approve or a budget to go past."""
    found = [(s, r) for s in sessions if s.status == "waiting_approval" for r in cards(rows, s)]
    if not found:
        return None

    def said(r: Any) -> str:
        p = r.payload
        if p.get("reason") == "budget":
            return str(p.get("summary"))
        return str(p.get("question") or p.get("title") or p.get("tool"))

    return Stand(
        "you",
        "; ".join(dict.fromkeys(said(r) for _, r in found)),
        next=then,
        since=min(_at(r) for _, r in found),
        answer=[
            {"by": "card", "session_id": str(s.id), "workspace_id": str(r.workspace_id),
             "call_id": r.payload.get("call_id"), "title": said(r)}
            for s, r in found
        ],
    )  # fmt: skip


def on_turn(rows: Sequence[Any], sessions: Iterable[Any], then: str | None) -> Stand | None:
    """The assistant works: the step it is on, or the model it waits for."""
    turns = {s.turn_id for s in sessions if s.status == "running"}
    mine = [r for r in rows if r.payload.get("turn_id") in turns]
    if not turns:
        return None
    ended = {r.payload.get("call_id") for r in mine if r.kind == "tool.finished"}
    open_ = [
        r for r in mine
        if r.kind == "tool.started" and r.payload.get("call_id") not in ended
    ]  # fmt: skip
    if open_:
        first = open_[0]
        title = str(first.payload.get("title") or first.payload.get("tool"))
        return Stand("me", title, next=then, why=first.payload.get("why"), since=_at(first))
    return Stand(
        "me", "I am working out the next step", next=then, since=_at(mine[-1]) if mine else None,
        why="the AI service has not answered yet; it is asked again by itself if it fails",
    )  # fmt: skip


def on_cut(
    rows: Sequence[Any], sessions: Sequence[Any], then: str | None, *, goes_on: bool,
    why: str | None = None,
) -> Stand | None:  # fmt: skip
    """The last turn ended before its work: it goes on by itself, or the person says so.
    ``goes_on``: this process holds the next try (``continuity.going_on``); ``why`` it does not."""

    ends = [
        r for r in reversed(rows)
        if r.kind == "turn.finished" and r.payload.get("role") == Role.ASSISTANT.value
    ]  # fmt: skip
    if not ends or ends[0].payload.get("status") not in (*continuity.CUT, "failed"):
        return None
    last, back = ends[0], then or "I go on from where I stopped"
    provider = last.payload.get("provider") or {}
    if last.payload["status"] == "failed":
        cause = "My last turn stopped on an error"
    elif last.payload.get("reason") == continuity.RESTARTED:
        cause = "The server restarted while I worked"
    elif last.payload["status"] == "incomplete":
        cause = "My last turn was cut off before its end"
    else:
        cause = "The AI service stopped answering"
    if goes_on and (at := last.payload.get("resume_at")):
        at = datetime.fromisoformat(at)
        if "wait_s" in provider:
            cause = "The AI service asked me to pause"
            why = f"its usage limit is reached; I go on by myself at {at:%H:%M} UTC"
        else:
            why = f"I try again by myself within {(at - _at(last)).total_seconds():.0f} seconds"
        return Stand("me", cause, since=_at(last), next=back, why=why)
    if last.payload["status"] == "failed":
        why = None  # the reason kept is that of a cut turn
    return Stand(
        "you", f"{cause} and I do not try again by myself"
        + (f" ({why.rstrip('.')})" if why else "")
        + ": write “continue” when you want me to go on", next=back, since=_at(last),
        answer=_message(sessions),
    )  # fmt: skip


def _message(sessions: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"by": "message", "session_id": str(sessions[0].id) if sessions else None}]


def on_words(rows: Sequence[Any], sessions: Sequence[Any], then: str | None) -> Stand:
    """Nothing runs and no card is open: the last word is the person's."""

    left = left_open(rows)
    said = next(
        (r for r in reversed(rows)
         if r.kind == "message.done" and r.payload.get("role") == Role.ASSISTANT.value), None,
    )  # fmt: skip
    if left:
        what = "the question you put off: " + "; ".join(left)
    elif said is None:
        what = "say what you want to find out, and I start"
    else:
        what = "nothing runs and no question is open: read my last message and write what is next"
    since = _at(said) if said is not None else None
    return Stand("you", what, next=then, since=since, answer=_message(sessions))


def after(phases: Sequence[Mapping[str, Any]]) -> str | None:
    """What comes next in the walk: what the current phase still owes, if anything."""
    now = next((p for p in phases if p["current"]), None)
    if now is None:
        return None
    if left := next((c["text"] for c in now["exit"] if not c["met"]), None):
        return left
    return None  # the name of a phase says nothing to the person


async def _elsewhere(app_state, db, workspace_id: UUID, then: str | None) -> Stand | None:
    """A request another Workspace has not answered: it works on it, or holds a card of its own."""
    for asked in (await requests.sent_by(db, workspace_id)).values():
        if asked.state != "waiting" or asked.workspace_id is None:
            continue
        target = await db.get(Workspace, UUID(asked.workspace_id))
        if target is None or all(r.finished for r in await runs.runs_of(db, target.id)):
            continue
        theirs = await _sessions(app_state, db, target.id)
        name = target.kind.capitalize()
        if held := on_cards(await _rows(db, target.id), theirs, then):
            held.what = f"in the {name} step, {held.what}"
            return held
        if any(s.status == "running" for s in theirs):
            return Stand(
                "me", f"The {name} step is answering what I asked it", since=_at(asked.first),
                next=then, why="this step cannot go on without it",
            )  # fmt: skip
    return None


async def _sessions(app_state, db, workspace_id: UUID) -> list[Any]:

    run_id = runs.run_key(workspace_id)[1]
    found = await db.scalars(
        select(AgentSession)
        .where(
            AgentSession.workspace_id == workspace_id,
            *([AgentSession.run_id == run_id] if run_id else []),
            AgentSession.role.not_in((Role.TUTOR.value, Role.CRITIC.value)),
            AgentSession.design_id.is_(None),  # an older conversation about one plan: read only
        )
        .order_by(AgentSession.created_at.desc())
    )
    turns = turns_of(app_state)
    return [_Session(s.id, s.turn_id, turns.status_of(s), continuity.decided(s)) for s in found]


@dataclass
class _Session:
    id: Any
    turn_id: str | None
    status: str
    decided: bool = False


async def _rows(db, workspace_id: UUID) -> list[StudyRecord]:
    """The latest events that say who is at work, in their order; not those of the readers under
    the assistant's call, which would push the assistant's own out of the window."""
    role = StudyRecord.payload["role"].as_string()
    found = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_(KINDS),
            or_(role.is_(None), role != Role.READER.value),
        )
        .order_by(StudyRecord.seq.desc())
        .limit(600)
    )
    return list(found)[::-1]


def on_ended(run: Mapping[str, Any]) -> Stand:
    """The last Run of the Workspace is over: only a completed one has done its work."""
    if run["status"] == "completed":
        return Stand("nobody", "Nothing is waited for: the work here is done")
    why = str(run.get("reason") or runs.NO_REASON).rstrip(".")
    return Stand(
        "nobody", f"The work here {run['status']} before it was done"
        f" ({why})", next="a message starts it again",
    )  # fmt: skip


async def stands(
    app_state, workspace: Workspace, phases: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The line for the Workspace now. ``phases``: its progress (``phases.progress``)."""

    then, now = after(phases), datetime.now(UTC)
    kind = kinds.kind_of(workspace.kind)
    async with study_reads(app_state, workspace.id) as db:
        sessions = await _sessions(app_state, db, workspace.id)
        rows = await _rows(db, workspace.id)
        found = on_cards(rows, sessions, then)
        if found is None and any(s.decided and s.status == "waiting_approval" for s in sessions):
            found = Stand(
                "you", "raise the project's budget: your answer is kept, and I go on with it by "
                "myself once the budget allows", next=then,
            )  # fmt: skip
        if found is None and kind.stands is not None:
            found = await kind.stands(app_state, db, workspace)
        found = on_turn(rows, sessions, then) or found
        if found is None:
            jobs = continuity.held_jobs(app_state)
            job = next((r for r in reversed(rows) if r.kind == "job.queued"
                        and r.payload.get("job_id") in jobs), None)  # fmt: skip
            if job is not None:
                what = str(job.payload.get("job")).replace("_", " ")
                found = Stand("me", f"The platform runs: {what}", next=then, since=_at(job),
                              why="it reads the whole table")  # fmt: skip
            elif background_of(app_state).running(workspace.id):
                found = Stand("me", "The independent review reads the work", next=then)
        if found is None and (count := await continuity.unread(db, workspace)):
            found = Stand(
                "you", f"write to me: {count} message{'s' if count > 1 else ''} from another step "
                f"wait{'' if count > 1 else 's'} for me to read", next=then,
                answer=_message(sessions),
            )  # fmt: skip
        if found is None:
            if over := await runs.ended_run(db, workspace.id):
                found = on_ended(over.finished.payload["data"])
        if found is None:
            found = (
                on_cut(
                    rows,
                    sessions,
                    then,
                    goes_on=runs.run_key(workspace.id) in continuity.going_on,
                    why=continuity.stopped_by.get(runs.run_key(workspace.id)),
                )  # fmt: skip
                or await _elsewhere(app_state, db, workspace.id, then)
                or on_words(rows, sessions, then)
            )
    return found.item(now)
