"""The studies of a project: each question it asked, with the Runs that answer it.

A project asks several questions, and one question may be tested by several designs. A study is one
Run of the question stage with the data Run it read, the design Runs made from what it handed on
and the execution Runs made from those designs. Runs are joined by what each recorded it was made
from, never by which is the newest: the newest Run of each stage may belong to different questions.

A design made without a question of the project (typed in, or read from a file) opens a study of
its own, so that nothing is left out."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace import runs
from management.workspace.models import StudyRecord

HANDED_QUESTION = "question.handed"
HANDED_DESIGN = "design.handed"
DESIGN = "design.protocol"
#: a Run that ended without its work: its line stands behind every other
ENDED_EARLY = {"stopped", "abandoned", "failed"}


def _light(run: dict[str, Any] | None) -> dict[str, Any] | None:
    keys = ("id", "number", "title", "status", "started_at", "started_by", "finished_at",
            "workspace")  # fmt: skip
    return None if run is None else {k: run.get(k) for k in keys}


def _question_of(record: StudyRecord) -> dict[str, Any]:
    """The question a design, or the first member of a handed family, was made from."""
    data = record.payload.get("data") or {}
    if record.object_kind == HANDED_DESIGN:
        members = data.get("members") or [{}]
        data = members[0].get("protocol") or {}
    question = data.get("question")
    return question if isinstance(question, dict) else {}


def _sources(run: dict[str, Any], kind: str | None = None) -> list[str]:
    """The Runs whose objects ``run`` was started from."""
    return list(dict.fromkeys(
        i["source_run"]["id"] for i in run.get("inputs") or []
        if i.get("source_run") and (kind is None or i.get("object_kind") == kind)
    ))  # fmt: skip


async def studies_of(db: AsyncSession, project_id: UUID) -> dict[str, Any]:
    """``studies``, the newest first, each with its ``lines`` (one per way it was tested, the one
    to read first in front), and ``unused_data``: the data Runs no question was asked of yet."""
    history = await runs.project_history(db, project_id)
    records = list(await db.scalars(
        select(StudyRecord).where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind.in_((HANDED_QUESTION, HANDED_DESIGN, DESIGN)),
            StudyRecord.kind.startswith("object."),
        ).execution_options(include_all_runs=True).order_by(StudyRecord.seq)
    ))  # fmt: skip
    return join(history, records)


def join(history: list[dict[str, Any]], records: list[Any]) -> dict[str, Any]:
    by_id = {r["id"]: r for r in history}
    of_kind: dict[str, list[dict[str, Any]]] = {}
    for run in history:  # the newest first
        of_kind.setdefault(run["workspace"]["kind"], []).append(run)

    # the question Run that handed on each object, and the questions each design Run works on
    handed_by = {str(r.object_id): str(r.run_id) for r in records
                 if r.object_kind == HANDED_QUESTION and r.run_id}  # fmt: skip
    asked: dict[str, list[str]] = {}
    family: dict[str, str | None] = {}
    words: dict[str, str] = {}
    for r in records:
        if r.object_kind == HANDED_QUESTION:
            document = (r.payload.get("data") or {}).get("document") or {}
            text = (document.get("question") or {}).get("text")
            if text and r.run_id:
                words[str(r.run_id)] = str(text)  # the last one handed on
            continue
        root = handed_by.get(str(_question_of(r).get("object_id")))
        if r.object_kind == HANDED_DESIGN:
            family[str(r.object_id)] = root
        elif r.version == 1 and r.run_id:
            asked.setdefault(str(r.run_id), []).append(root or "")

    def roots(design: dict[str, Any]) -> list[str]:
        # a Run is started with every question pinned at the time: its designs say which it is
        # about, and only a Run with no design yet is read by what it was started from
        found = asked.get(design["id"])
        if found is None:
            found = _sources(design, HANDED_QUESTION)
        known = [x for x in dict.fromkeys(found) if x in by_id]
        return known or [design["id"]]

    lines: dict[str, list[dict[str, Any]]] = {}
    for design in of_kind.get("design", []):
        for root in roots(design):
            tested = [
                run for run in of_kind.get("execution", [])
                if design["id"] in _sources(run, HANDED_DESIGN)
                and _about(run, family) in (None, root)
            ]  # fmt: skip
            lines.setdefault(root, []).extend(
                {"design": design, "execution": run} for run in tested or [None]
            )

    studies = []
    for root in [*of_kind.get("question", []), *of_kind.get("design", [])]:
        question = root if root["workspace"]["kind"] == "question" else None
        if question is None and root["id"] not in lines:
            continue
        data = next((by_id[x] for x in _sources(question or {}) if x in by_id), None)
        studies.append({
            "id": root["id"],
            "question": words.get(root["id"]),
            "data": _light(data),
            "hypothesis": _light(question),
            "lines": [
                {"id": (line["execution"] or line["design"])["id"],
                 "design": _light(line["design"]), "execution": _light(line["execution"])}
                for line in _ordered(lines.get(root["id"], []))
            ],
            "last_started_at": max(
                run["started_at"] for run in (
                    root, *(r for line in lines.get(root["id"], [])
                            for r in (line["design"], line["execution"]) if r))),
        })  # fmt: skip
    used = {s["data"]["id"] for s in studies if s["data"]}
    return {
        "studies": sorted(studies, key=lambda s: s["last_started_at"], reverse=True),
        "unused_data": [_light(r) for r in of_kind.get("data", [])
                        if r["id"] not in used and r["status"] not in ENDED_EARLY],
    }  # fmt: skip


def _about(run: dict[str, Any], family: dict[str, str | None]) -> str | None:
    """The question an execution Run answers, when what it was handed names one."""
    return next((family[i["object_id"]] for i in run.get("inputs") or []
                 if family.get(i.get("object_id"))), None)  # fmt: skip


def _ordered(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The line to read first in front: one that went as far as Execution, then the newest. A
    design that ended early and was never run is left out when another line stands."""

    def weight(line: dict[str, Any]) -> tuple:
        tip = line["execution"] or line["design"]
        return tip["status"] not in ENDED_EARLY, line["execution"] is not None, tip["started_at"]

    kept = [x for x in lines if x["execution"] or x["design"]["status"] not in ENDED_EARLY]
    return sorted(kept or lines, key=weight, reverse=True)


def runs_in(study: dict[str, Any], line_id: str | None) -> dict[str, dict[str, Any] | None] | None:
    """The Run of each stage in one line of ``study``; None when it has no such line."""
    line: dict[str, Any] | None = next(iter(study["lines"]), None)
    if line_id is not None:
        line = next((x for x in study["lines"] if x["id"] == line_id), None)
        if line is None:
            return None
    return {
        "data": study["data"],
        "question": study["hypothesis"],
        "design": line and line["design"],
        "execution": line and line["execution"],
    }
