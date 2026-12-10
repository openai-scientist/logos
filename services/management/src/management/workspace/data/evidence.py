"""The Evidence Registry of a Dataset Workspace (``logos_agent.evidence``), built by code from
its Study Record: the objects of its core (findings, column meanings, runs of code, number
warnings, limitations) and the records of its turns (the researcher's answers and the critic's
checks of them, what the agent settled or chose). It writes nothing."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_agent.evidence import Entry, counts
from logos_data.objects import (
    CleanVersion,
    ColumnMeaning,
    DatasetVersion,
    Evidence,
    Finding,
    Limitation,
    NumberWarning,
    Run,
    Stored,
)
from logos_dataset.cleaning import current
from sqlalchemy import select

from management.workspace.data.agent import ASK, METHOD_CHOSEN
from management.workspace.data.critic import (
    ANSWER_CHECK_FAILED,
    ANSWER_CHECKED,
    ANSWER_CHECKING,
    ANSWER_CONTRADICTION,
    ANSWER_UNCHECKED,
)
from management.workspace.data.store import WorkspaceRecord
from management.workspace.models import StudyRecord
from management.workspace.record import study_reads

#: What the critic's check of an answer says of it, by the record of the check.
CHECKED = {
    ANSWER_CHECKING: "checking",
    ANSWER_CHECKED: "not_contradicted",  # a critic's silence is not a proof
    ANSWER_CONTRADICTION: "contradicted",
    ANSWER_CHECK_FAILED: "unchecked",
    ANSWER_UNCHECKED: "unchecked",
}
SETTLED = ("role.settled", "timing.settled")
#: Records that say what a claim may not be read as.
LIMITS = ("claim.lowered", "ask.limitation")
COMMAND_SHOWN = 400


def objects(record: WorkspaceRecord) -> dict[str, Any]:
    """The entries of the core's objects, and the data version they are measured against."""
    items = list(record.items())
    by_id = {i.id: i for i in items}
    versions = [i for i in items if isinstance(i, DatasetVersion)]
    latest = versions[-1] if versions else None

    def root(item: Stored, depth: int = 0) -> DatasetVersion | None:
        for parent in item.based_on:
            found = by_id.get(parent)
            if isinstance(found, DatasetVersion):
                return found
            if isinstance(found, CleanVersion):
                return by_id.get(found.dataset_version)  # type: ignore[return-value]
        if depth < 3:
            for parent in item.based_on:
                found = by_id.get(parent)
                if found is not None and not isinstance(found, DatasetVersion):
                    deeper = root(found, depth + 1)
                    if deeper is not None:
                        return deeper
        return None

    def version(item: Stored) -> tuple[dict[str, Any] | None, bool]:
        found = root(item)
        if found is None:
            return None, False
        described = {"data_version": found.id, "rows": found.rows, "columns": found.columns,
                     "tier1_sha256": found.tier1_sha256}  # fmt: skip
        return described, latest is not None and found.id != latest.id

    warned: dict[str, list[str]] = {}
    for w in (i for i in items if isinstance(i, NumberWarning)):
        warned.setdefault(w.about, []).extend(w.numbers)
    entries: list[Entry] = []
    findings = current([i for i in items if isinstance(i, Finding)])
    for f in findings:
        if f.kind == "skipped":
            continue  # a check that did not run claims nothing: it is a limitation
        where, stale = version(f)
        backed = any(isinstance(by_id.get(b), Evidence | Run) for b in f.based_on)
        verification = (
            "contradicted"
            if f.source == "rejected"
            else "verified"
            if f.source == "library" or backed
            else "unchecked"
        )
        part = None if f.part == "all" else f"Reads only the {f.part} part of the data."
        entries.append(Entry(
            id=f.id,
            claim=f"{f.check} ({f.kind}) on " + (", ".join(f.columns) or "the whole table"),
            type="calculation" if f.statistics else "fact",
            source={"kind": f.source, "check": f.check, "based_on": list(f.based_on)},
            method=f"{f.check}@{f.check_version}" + (f" {f.params}" if f.params else ""),
            version=where, verification=verification,
            limitation=f.reason if f.source == "rejected" else part, stale=stale,
            values={"counts": f.counts, "statistics": f.statistics} or None,
            warnings=warned.get(f.id, []),
        ))  # fmt: skip
    for m in current([i for i in items if isinstance(i, ColumnMeaning)]):
        where, stale = version(m)
        entries.append(Entry(
            id=m.id,
            claim=f"Column {m.column}: {m.meaning}" + (f" ({m.unit})" if m.unit else "")
            + f", role {m.role}",
            type="literature" if m.document else "inference",
            source={"kind": "document" if m.document else "agent", "document": m.document,
                    "quote": m.quote, "proposed_by": m.proposed_by,
                    "confirmed_by": m.confirmed_by},
            method="quoted word for word, found by code in the document" if m.sourced else None,
            version=where,
            verification="verified" if m.sourced else "unchecked",
            limitation=None if m.sourced else "no source",
            stale=stale, warnings=warned.get(m.id, []),
        ))  # fmt: skip
    for r in (i for i in items if isinstance(i, Run) and i.execution_status == "succeeded"):
        where, stale = version(r)
        held = r.output_status == "withheld"
        entries.append(Entry(
            id=r.id,
            claim=f"Code run #{r.sequence}",
            type="calculation",
            source={"kind": "sandbox", "tables": r.tables, "image": r.image},
            method=r.command[:COMMAND_SHOWN],
            version=where or {"tables": r.tables},
            verification="unchecked" if held else "verified",
            limitation=f"Result held back ({r.reason_code})." if held else None,
            stale=stale, values=None if held else {"output_sha256": r.output_sha256},
        ))  # fmt: skip
    limitations = [
        {"id": x.id, "kind": x.kind, "text": x.text, "columns": x.columns}
        for x in items
        if isinstance(x, Limitation)
    ] + [
        {"id": f.id, "kind": "check_skipped", "text": f"Check {f.check} did not run"
         + (f": {f.reason}" if f.reason else (f" ({f.counts})" if f.counts else "")) + ".",
         "columns": f.columns}
        for f in findings
        if f.kind == "skipped"
    ]  # fmt: skip
    return {
        "current_version": None if latest is None else latest.id,
        "entries": entries,
        "limitations": limitations,
    }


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
                limitation="The agent chose the method; you may change it.",
            ))  # fmt: skip
    limits = [
        {"id": str(r.id), "kind": r.kind, "text": (r.payload or {}).get("summary")}
        for r in rows
        if r.kind in LIMITS
    ]
    return entries, limits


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
    """The answer of the route: the entries (filtered by ``only``), the counts of all of them,
    the limitations and the current data version."""
    every = [*made["entries"], *turns]
    return {
        "current_version": made["current_version"],
        "counts": counts(every),
        "entries": [e.model_dump(mode="json") for e in filtered(every, **only)],
        "limitations": [*made["limitations"], *limits],
    }
