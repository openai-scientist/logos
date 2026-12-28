"""The Evidence Registry every Workspace kind shares (``logos_agent.evidence``): the part its
turns write and the part it inherits. A kind adds the entries of its own core objects.

From the turns: each answer of the researcher (a fact with the critic's check of it, or a value
they decided), what the agent settled and the methods it chose, and the limits the turns set.
Inherited: what a Workspace rests on carries its limits along. An input pinned from another
Workspace brings that Workspace's limits as they stood at the pin, and a claim that Workspace
lowered on everything lowers the claim of this one: a question cannot claim more than the data
it stands on. It writes nothing."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_agent.evidence import Entry, counts
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace import objects
from management.workspace.ask import ASK, CLAIM_LOWERED, METHOD_CHOSEN
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import study_reads

# ---- the critic's check of the researcher's answer: the records it writes ----------------------
ANSWER_CONTRADICTION = "critic.answer_contradiction"
ANSWER_UNCHECKED = "critic.answer_unchecked"
#: The check of an answer runs in the background: started, then one of its ends.
ANSWER_CHECKING = "critic.answer_checking"
ANSWER_CHECKED = "critic.answer_checked"
ANSWER_CHECK_FAILED = "critic.answer_check_failed"
#: the critic concluded that what it read does not settle the answer
ANSWER_UNSETTLED = "critic.answer_unsettled"

#: What the critic's check of an answer says of it, by the record of the check.
CHECKED = {
    ANSWER_CHECKING: "checking",
    # the critic concluded consistent, with evidence code checked: two models can agree and
    # both be wrong, so it is not a proof
    ANSWER_CHECKED: "not_contradicted",
    ANSWER_CONTRADICTION: "contradicted",
    ANSWER_UNSETTLED: "unchecked",
    ANSWER_CHECK_FAILED: "unchecked",
    ANSWER_UNCHECKED: "unchecked",
}
SETTLED = ("role.settled", "timing.settled")
#: Records that say what a claim may not be read as.
LIMITS = (CLAIM_LOWERED, "ask.limitation")


async def from_turns(app_state, workspace_id: UUID) -> tuple[list[Entry], list[dict[str, Any]]]:
    """The entries of the turns' records: each answer of the researcher (a fact with the
    critic's check of it, or a value they decided), what the agent settled and the methods it
    chose; and the limits the turns set."""
    async with study_reads(app_state, workspace_id) as db:
        rows = list(
            await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind.in_(
                        ["approval.requested", "approval.decided", *CHECKED, *SETTLED,
                         METHOD_CHOSEN, *LIMITS]
                    ),
                )
                .order_by(StudyRecord.seq.asc())
            )
        )  # fmt: skip
    asked = {
        (r.payload or {}).get("call_id"): r
        for r in rows
        if r.kind == "approval.requested" and (r.payload or {}).get("tool") == ASK
    }
    checks: dict[str, str] = {}
    for r in rows:
        if r.kind in CHECKED:
            checks[str((r.payload or {}).get("question"))] = CHECKED[r.kind]
    entries: list[Entry] = []
    for r in rows:
        p = r.payload or {}
        if r.kind == "approval.decided" and p.get("call_id") in asked:
            q = asked[p["call_id"]].payload or {}
            # ``delegate`` (handed to the system) is a response of an older flow, still read
            if p.get("response") not in ("choose", "answer", "delegate"):
                continue
            fact = q.get("kind") == "fact"
            given = p.get("answer") if p.get("response") != "delegate" else None
            entries.append(Entry(
                id=str(r.id),
                claim=f"{q.get('question')} → "
                + (str(given) if given is not None else "handed to the system"),
                type="fact" if fact else "value",
                source={"kind": "researcher", "question": q.get("question"),
                        "seq": r.seq, "asked_seq": asked[p["call_id"]].seq},
                verification=(checks.get(str(q.get("question")), "unchecked") if fact
                              else "decided"),
                limitation=None if given is not None else "The researcher handed it to the system: "
                "the safe default applies, the claim is lowered on the question's scope.",
            ))  # fmt: skip
        elif r.kind in SETTLED:
            entries.append(Entry(
                id=str(r.id), claim=str(p.get("summary")), type="inference",
                source={"kind": "agent", "by": p.get("by"), "evidence": p.get("evidence"),
                        "seq": r.seq},
                method=p.get("reason"), verification="unchecked",
                limitation="The agent settled it from evidence; you may change it.",
            ))  # fmt: skip
        elif r.kind == METHOD_CHOSEN:
            entries.append(Entry(
                id=str(r.id), claim=str(p.get("chosen")), type="method",
                source={"kind": "agent", "question": p.get("question"), "seq": r.seq},
                method=p.get("consequence"), verification="unchecked",
                limitation="Assumed without asking you: say so if you want it done another way.",
            ))  # fmt: skip
    limits = [
        {"id": str(r.id), "kind": r.kind, "text": (r.payload or {}).get("summary")}
        for r in rows
        if r.kind in LIMITS
    ]
    return entries, limits


async def pins(db: AsyncSession, workspace_id: UUID) -> list[tuple[Workspace, int | None]]:
    """The Workspaces this one pins an input of, each with where the pin ends in its record (the
    record that made the version pinned; None when that record is not found)."""
    out = []
    from management.workspace import intake

    workspace = await db.get(Workspace, workspace_id)
    for item in await intake.inputs(db, workspace):
        if item.source_workspace_id is None:
            continue
        source = await db.get(Workspace, item.source_workspace_id)
        if source is None:
            continue
        made = await objects.creation(db, source.project_id, item.object_id, item.version)
        if made is not None:
            out.append((source, made.seq))
    return out


async def _limits_of(db: AsyncSession, workspace_id: UUID, until: int | None) -> list[StudyRecord]:
    query = select(StudyRecord).where(
        StudyRecord.workspace_id == workspace_id, StudyRecord.kind.in_(LIMITS)
    )
    if until is not None:
        query = query.where(StudyRecord.seq <= until)
    return list(await db.scalars(query.order_by(StudyRecord.seq.asc())))


async def inherited(db: AsyncSession, workspace_id: UUID) -> list[dict[str, Any]]:
    """The limits of the Workspaces this one pins an input of, as they stood at the pin, each
    naming the Workspace it comes from."""
    out = []
    for source, until in await pins(db, workspace_id):
        for r in await _limits_of(db, source.id, until):
            p = r.payload or {}
            out.append(
                {
                    "id": str(r.id),
                    "kind": r.kind,
                    "text": p.get("summary"),
                    "scope": p.get("scope"),
                    "from": {"workspace": str(source.id), "kind": source.kind, "name": source.name},
                }
            )
    return out


async def lowered(db: AsyncSession, workspace_id: UUID) -> bool:
    """Whether a claim lowered on everything holds this Workspace back: its own (the researcher
    left to the system something the whole Workspace rests on), or one of a Workspace it pins an
    input of, as it stood at the pin. A lowering with a scope (some columns) lowers only what
    rests on them."""
    rows = await _limits_of(db, workspace_id, None)
    for source, until in await pins(db, workspace_id):
        rows += await _limits_of(db, source.id, until)
    return any(r.kind == CLAIM_LOWERED and not (r.payload or {}).get("scope") for r in rows)


def filtered(
    entries: list[Entry], *, type: str | None, verification: str | None, stale: bool | None
) -> list[Entry]:
    return [
        e
        for e in entries
        if (type is None or e.type == type)
        and (verification is None or e.verification == verification)
        and (stale is None or e.stale == stale)
    ]


def registry(made: dict[str, Any], turns: list[Entry], limits: list[dict[str, Any]], **only):
    """The answer of an evidence route: the entries (filtered by ``only``), the counts of all of
    them, the limitations and the current data version."""
    every = [*made["entries"], *turns]
    return {
        "current_version": made["current_version"],
        "counts": counts(every),
        "entries": [e.model_dump(mode="json") for e in filtered(every, **only)],
        "limitations": [*made["limitations"], *limits],
    }
