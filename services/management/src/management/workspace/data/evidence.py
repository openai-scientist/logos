"""The Evidence Registry of a Dataset Workspace (``logos_agent.evidence``), built by code from
its Study Record: the objects of its core (findings, column meanings, runs of code, number
warnings, limitations); the records of its turns (the researcher's answers and the critic's
checks of them, what the agent settled or chose) are the part every kind shares
(``management.workspace.evidence``). It writes nothing."""

from __future__ import annotations

from typing import Any

from logos_agent.evidence import Entry
from logos_data.kinds import words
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

from management.workspace.data.store import WorkspaceRecord
from management.workspace.evidence import from_turns, registry  # noqa: F401 (shared part)

COMMAND_SHOWN = 400
QUOTE_FOUND = "The quote was found in its source; the assistant judged what it means."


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
            claim=f"{words(f.kind)}: " + (", ".join(f.columns) or "the whole table"),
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
            verification="unchecked",  # code finds the words, it never reads what they mean
            limitation=QUOTE_FOUND if m.sourced else "no source",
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
