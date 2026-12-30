"""What became of the requests a Workspace sent to others: the one reading of it.

A person approving a request says the work may be done, not that it was: it stays ``waiting``
until the Workspace asked answers. ``done`` and ``not_done`` are that answer, ``rejected`` is a
person's no, ``limited`` is the asker carrying what is missing as a limitation."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from logos_agent import Role
from logos_agent.events import TURN_STARTED
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import study_reads

SENT, ANSWERED, DECIDED = "request.sent", "request.answered", "request.decided"
#: the asker's own note of what it asked, by kind of Workspace
ASKED = ("design.request", "execution.request")
LIMITED = "design.request_limited"
KINDS = (SENT, ANSWERED, DECIDED, *ASKED, LIMITED)


@dataclass
class Sent:
    """One request. ``first``: the row that sent it; ``last``: the row its state comes from."""

    id: str
    first: Any
    last: Any
    workspace_id: str | None = None
    what: str | None = None
    to: str | None = None
    #: the versions the asker read when it asked
    reads: list[str] | None = None
    state: Literal["waiting", "done", "not_done", "rejected", "limited"] = "waiting"


def sent(rows: Iterable[Any]) -> dict[str, Sent]:
    """The requests of a Workspace's own record rows, in the order they were sent."""
    out: dict[str, Sent] = {}
    for row in rows:
        if row.kind not in KINDS:
            continue
        body, refs = row.payload or {}, row.refs or []
        named = next((r["id"] for r in refs if r["kind"] != "workspace"), None)
        key = str(body.get("request_id") or named)
        it = out.setdefault(key, Sent(key, row, row))
        if row.kind == SENT:
            it.workspace_id = next((r["id"] for r in refs if r["kind"] == "workspace"), None)
        elif row.kind in ASKED:
            it.what, it.to, it.reads = body.get("what"), body.get("to"), body.get("reads")
        elif row.kind == ANSWERED:
            it.state, it.last = "done" if body.get("done") else "not_done", row
        elif row.kind == LIMITED:
            it.state, it.last = "limited", row
        elif body.get("status") == "rejected" and it.state == "waiting":
            it.state, it.last = "rejected", row
    return out


async def _stands(app_state, it: Sent) -> bool:
    """Whether what made the platform close a request holds still: the Workspace asked cannot
    start a turn, or its assistant left it and has done nothing since."""
    from management.workspace.turns import ensure_startable

    async with study_reads(app_state, UUID(it.workspace_id)) as db:
        target = await db.get(Workspace, UUID(it.workspace_id))
        if target is None:
            return True
        since = await db.scalar(select(StudyRecord.id).where(
            StudyRecord.workspace_id == target.id, StudyRecord.kind == TURN_STARTED,
            StudyRecord.payload["role"].as_string() == Role.ASSISTANT.value,
            StudyRecord.created_at > it.last.created_at,
        ).limit(1))  # fmt: skip
    if it.last.payload.get("tried") and since is None:
        return True
    try:
        await ensure_startable(app_state, target, Role.ASSISTANT, "request")
    except APIError:
        return True
    return False


async def asked_before(
    app_state, workspace_id: UUID, to: str, what: str, reads: list[str]
) -> dict | None:
    """The same request, in the same words, to the same step, when asking again gives nothing new:
    it still waits; it was answered, or refused by a person, on the versions ``reads`` names; or
    what made the platform close it holds still. Not under a Workspace's lock: it reads two."""
    async with study_reads(app_state, workspace_id) as db:
        asked = await sent_by(db, workspace_id)
    for it in reversed(asked.values()):
        if it.to == to and it.workspace_id and str(it.what).split() == what.split():
            if it.state == "waiting":
                return {"requested": it.id, "asked_before": it.state}
            closed = it.last.kind == ANSWERED and it.last.actor_kind == "platform"
            if it.reads != reads or it.state == "limited":
                return None
            if closed and not await _stands(app_state, it):
                return None
            return {"requested": it.id, "asked_before": it.state,
                    "answer": it.last.payload.get("text") or "a person said no to it"}  # fmt: skip
    return None


async def sent_by(db, workspace_id: UUID) -> dict[str, Sent]:
    return sent(await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind.in_(KINDS))
        .order_by(StudyRecord.seq)
    ))  # fmt: skip
