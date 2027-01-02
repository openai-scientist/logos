"""The researcher's own documents in a Question: which they chose, and what became of each: read,
quoted, set aside with why, not read yet, or no longer there."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from logos_question import studies
from logos_question.objects import ScreeningDecision
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import intake, runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.run_scope import run_key

#: the calls that read a document (``arguments`` name it by its context id)
READS = ("read_input", "question_search_literature", "question_read_papers")


async def read_ids(db: AsyncSession, workspace: Workspace, run: runs.Run) -> set[str]:
    """The context ids of the documents the agent opened since the study began."""
    rows = await db.scalars(
        select(StudyRecord.payload).where(
            StudyRecord.workspace_id == workspace.id,
            StudyRecord.kind == "tool.started",
            StudyRecord.payload["tool"].as_string().in_(READS),
            StudyRecord.seq > run.since,
        )
    )
    said = "\n".join(json.dumps(p.get("arguments")) for p in rows)
    return {d for d in (doc_id(x) for x in run.chosen_documents) if d in said}


def doc_id(document: dict[str, Any]) -> str:
    return f"doc:{document['sha256'][:12]}"


async def of_study(db: AsyncSession, workspace: Workspace, record) -> list[dict[str, Any]]:
    """Every chosen document with its ``status``, where it is quoted and why it is not used."""
    history = await runs.runs_of(db, workspace.id)
    asked = run_key(workspace.id)[1]
    run = next((r for r in reversed(history) if not asked or r.id == asked), None)
    if run is None or not run.chosen_documents:
        return []
    read = await read_ids(db, workspace, run)
    gone = {d["file_id"] for d in await intake.gone(
        db, workspace.project_id, {"documents": run.chosen_documents})}  # fmt: skip
    papers: dict[str, list[str]] = {}
    for paper in studies.found(record).values():
        for source in paper.source_records:
            if source.get("provider") == "project_documents":
                papers.setdefault(str(source.get("source_id")), []).append(paper.id)
    papers |= {t.url: [*papers.get(t.url, []), p] for p, t in studies.full_texts(record).items()
               if t.url.startswith("doc:")}  # fmt: skip
    cards = studies.current_cards(record)
    screened = {d.paper_id: d for d in record.items(ScreeningDecision)}
    out = []
    for document in run.chosen_documents:
        key = doc_id(document)
        mine = set(papers.get(key, []))
        quoted = [c.id for c in cards if c.paper in mine and c.included]
        aside = [screened[p].reason for p in mine
                 if p in screened and screened[p].outcome == "exclude"]  # fmt: skip
        status = (
            "quoted" if quoted
            else "gone" if document["file_id"] in gone
            else "set_aside" if aside
            else "read" if key in read or mine
            else "not_read"
        )  # fmt: skip
        out.append({"id": key, **document, "status": status, "quoted_in": quoted,
                    "why_not_used": aside[-1] if aside and not quoted else None})  # fmt: skip
    return out


async def add(
    db: AsyncSession, workspace: Workspace, file_ids: list[UUID], *, actor_user_id: UUID
) -> list[dict[str, Any]]:
    """Choose more documents for the open Run: it reads them from its next turn on, and the
    record says when they joined."""
    run = await runs.open_run(db, workspace.id)
    if run is None:
        raise APIError(409, "NO_RUN", "Start a Run or send a message, then add the documents")
    asked = intake.QuestionIntake(
        mode="dsw", documents=[intake.DocumentSelection(file_id=f) for f in file_ids]
    )
    chosen = (await intake.snapshot(db, workspace.project_id, asked))["documents"]
    held = {d["file_id"] for d in run.chosen_documents}
    new = [d for d in chosen if d["file_id"] not in held]
    if new:
        await runs.add_documents(db, workspace, run, new, actor_user_id=actor_user_id)
    return new
