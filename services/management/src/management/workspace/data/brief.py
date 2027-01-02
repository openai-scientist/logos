"""The critic's brief: what the assistant started from, written by code from the Study Record, never
from the assistant's words. The data version, the purpose and the outcome, the seal, the source
documents (by name), the researcher's own answers and the context of the data (the domain the
agent settled with its evidence, its certainty and datasheet, or the researcher's correction): a
record of evidence the critic can check, not the assistant's prose. No finding of the agent, no
step, no recipe, no run."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from logos_data.objects import DatasetVersion, Document
from logos_data.statements import IN_WORDS
from logos_dataset.context import context_of
from logos_dataset.handoff import answers
from logos_dataset.seal import split_in_use
from sqlalchemy import select

from management.workspace.ask import RESOLVED
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.data.lifecycle import opening
from management.workspace.data.store import WorkspaceRecord
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, study_reads
from management.workspace.run_scope import data_floor


def _context(record: WorkspaceRecord) -> dict[str, Any] | None:
    found = context_of(record)
    if found is None:
        return None
    return {
        "domain": found.domain,
        "certainty": found.certainty,
        "datasheet": dict(found.datasheet),
        "evidence": list(found.evidence),
        "alternatives": list(found.alternatives),
        "by": found.by,
    }


def _core(record: WorkspaceRecord) -> dict[str, Any]:
    if not list(record.items(DatasetVersion)):
        return {"data_version": None}
    work = service.cleaning(record)
    version = work.version
    seal = work.seal
    return {
        "data_version": {"id": version.id, "rows": version.rows, "columns": version.columns},
        "outcome": work.outcome,
        # no outcome named yet and none to name read alike: the second is an answer already given
        **(
            {"outcome_settled": "the researcher said the data has no outcome yet"}
            if work.outcome is None and work.declared()
            else {}
        ),
        "seal": None
        if seal is None
        else {"method": seal.method, "fraction": seal.fraction, "label": seal.label},  # type: ignore[attr-defined]
        **(
            {"split_in_use": service.as_proposed(held)}
            if seal is None
            and (held := split_in_use(record, work.version.tier1_sha256)) is not None
            else {}
        ),
        "documents": [d.name for d in record.items(Document)],  # type: ignore[attr-defined]
        "context": _context(record),
        "timing_answers": [
            {
                "column": c,
                "when": IN_WORDS[s.value],
                "status": s.status,
                # the reason of an assumption is the assistant's own words
                **({} if s.status == "assumed" else {"reason": s.words}),
            }
            for c, s in answers(work).items()
        ],  # fmt: skip
    }


async def brief(
    app_state, workspace_id: UUID, actor: Actor, *, questions: bool = False
) -> dict[str, Any]:
    """The brief as data. ``questions``: each answer with the question it is to, for the
    assistant; the blind analysis gets the answers alone, as the questions are the assistant's."""
    core = await jobs_of(app_state).run(app_state, workspace_id, _core, actor)
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        opened = await opening(db, workspace)
        rows = await db.scalars(
            select(StudyRecord).where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.seq > await data_floor(db, workspace_id),
                StudyRecord.kind == RESOLVED,
            )
        )
        answers = [
            {"question": p.get("question", ""), "answer": p["answer"]} if questions else p["answer"]
            for p in (r.payload or {} for r in rows)
            if p.get("answer")
        ]
    return {
        **core,
        "purpose": None if opened is None else opened.purpose,
        "researcher_answers": answers,
    }


def brief_text(given: dict[str, Any]) -> str:
    return "The Workspace's original inputs (from the Study Record):\n" + json.dumps(
        given, ensure_ascii=False, sort_keys=True
    )
