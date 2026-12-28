"""What became of the requests a Workspace sent to others: the one reading of it.

A person approving a request says the work may be done, not that it was: it stays ``waiting``
until the Workspace asked answers. ``done`` and ``not_done`` are that answer, ``rejected`` is a
person's no, ``limited`` is the asker carrying what is missing as a limitation."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import select

from management.workspace.models import StudyRecord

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
            it.what = body.get("what")
        elif row.kind == ANSWERED:
            it.state, it.last = "done" if body.get("done") else "not_done", row
        elif row.kind == LIMITED:
            it.state, it.last = "limited", row
        elif body.get("status") == "rejected" and it.state == "waiting":
            it.state, it.last = "rejected", row
    return out


async def sent_by(db, workspace_id: UUID) -> dict[str, Sent]:
    return sent(await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind.in_(KINDS))
        .order_by(StudyRecord.seq)
    ))  # fmt: skip
