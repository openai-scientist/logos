"""The studies one paper is written from: which a member may choose, whether they make one paper,
and the three documents the writing engine reads of them.

A study may be chosen once its research package was approved for writing: a link from Execution to
a Writing Workspace that a Project Manager approved and its sender accepted. A study of another
project may be chosen by a member of that project; the approval read is that project's own.

Studies are chosen by the question they ask. The list says what each compares and never what it
found, the reason for the choice is asked for and printed in the paper, and an approved study of
the same comparison that is not chosen needs a reason too, printed beside it."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.pdp import Action, decide
from management.core.errors import APIError
from management.core.sessions import Principal
from management.projects.models import Project, ProjectMembership
from management.workspace import links
from management.workspace.models import StudyRecord, Workspace
from management.workspace.writing import bridge, sources, studies

Json = dict[str, Any]


class StudyRef(BaseModel):
    object_id: str = Field(min_length=1, max_length=120)
    version: int = Field(ge=1)


class NamedStudy(StudyRef):
    #: What the paper calls the study: the name of its data, as a rule.
    name: str = Field(min_length=1, max_length=60)


class LeftOut(StudyRef):
    reason: str = Field(min_length=5, max_length=400)


class ChosenIn(BaseModel):
    studies: list[NamedStudy] = Field(min_length=1, max_length=studies.MOST)


class StudiesIn(ChosenIn):
    question: str = Field(min_length=10, max_length=600)
    purpose: str = Field(min_length=10, max_length=500)
    reason: str = Field(min_length=10, max_length=600)
    left_out: list[LeftOut] = Field(default_factory=list, max_length=20)


async def _projects(db: AsyncSession, principal: Principal, own: UUID) -> list[Project]:
    """The projects whose approved studies the member may read: this one first, then every other
    one they are an active member of."""
    ids = list(
        await db.scalars(
            select(ProjectMembership.project_id).where(
                ProjectMembership.user_id == principal.user.id,
                ProjectMembership.status == "active",
            )
        )
    )
    allowed = []
    for project_id in sorted(set(ids), key=lambda x: (x != own, str(x))):
        if (await decide(db, principal.user.id, Action.PROJECT_READ, project_id)).allowed:
            allowed.append(await db.get(Project, project_id))
    return [p for p in allowed if p is not None]


async def _approved(db: AsyncSession, project_id: UUID) -> dict[str, tuple[int, StudyRecord]]:
    """The research packages of a project approved for writing: object id -> the newest version
    an accepted link carried, and that link."""
    out: dict[str, tuple[int, StudyRecord]] = {}
    for row in await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_kind == links.LINK,
            StudyRecord.status == links.ACCEPTED,
        )
        .order_by(StudyRecord.created_at.asc(), StudyRecord.seq.asc())
    ):
        data = (row.payload or {}).get("data") or {}
        for i in (data.get("decision") or {}).get("approved_items") or []:
            held = out.get(str(i["object_id"]))
            if i["kind"] == sources.PACKAGE and (held is None or int(i["version"]) > held[0]):
                out[str(i["object_id"])] = (int(i["version"]), row)
    return out


async def _built(db: AsyncSession, project_id: UUID, object_id: str, version: int):
    """(package, its three documents) of one study, or why it cannot be written from."""
    try:
        package = await sources.package_at(db, project_id, object_id, version)
    except APIError as error:  # withdrawn, changed, or made of columns now marked as personal
        return {"title": None}, error.message
    if package is None:
        return None, "The research package is missing"
    try:
        known = await sources.recorded(db, project_id, package)
        return package, await asyncio.to_thread(bridge.build, package["files"], **known)
    except bridge.BridgeRefused as error:
        return package, str(error)


def _compared(erp: Json) -> list[str]:
    """What the study compares, in words: "A against B, in Brier score". Never what it found."""
    spec = erp["protocol"]["specification"]
    names = {t["treatment_id"]: t["name"] for t in spec["treatments"]}
    metrics = {m["metric_id"]: m["name"] for m in spec["metrics"]}
    found = (studies.signature(erp, h["hypothesis_id"]) for h in spec["hypotheses"])
    return [f"{names[s[1]]} against {names[s[2]]}, in {metrics[s[0]]}" for s in found if s]


async def _candidates(db: AsyncSession, principal: Principal, own: UUID) -> list[Json]:
    out = []
    for project in await _projects(db, principal, own):
        for object_id, (version, link) in (await _approved(db, project.id)).items():
            package, built = await _built(db, project.id, object_id, version)
            if package is None:
                continue
            out.append(
                {
                    "project": project,
                    "object_id": object_id,
                    "version": version,
                    "approved_at": link.created_at,
                    "package": package,
                    "built": None if isinstance(built, str) else built,
                    "problem": built if isinstance(built, str) else None,
                }
            )
    return out


def _name(erp: Json) -> str:
    """The name offered for a study: that of its data, without what stands in brackets."""
    data = erp["provenance"]["data"]
    return str(data[0]["name"]).partition(" (")[0].strip()[:60] if data else ""


async def listed(db: AsyncSession, principal: Principal, workspace: Workspace) -> list[Json]:
    out = []
    for c in await _candidates(db, principal, workspace.project_id):
        erp = c["built"][0] if c["built"] else None
        data = (erp["provenance"]["data"] or [{}])[0] if erp else {}
        spec = erp["protocol"]["specification"] if erp else {}
        out.append(
            {
                "object_id": c["object_id"],
                "version": c["version"],
                "title": c["package"]["title"],
                "project": {
                    "id": str(c["project"].id),
                    "name": c["project"].name,
                    "own": c["project"].id == workspace.project_id,
                },
                "approved_at": c["approved_at"].isoformat(),
                "locked_at": erp["protocol"]["lock"]["frozen_at"] if erp else None,
                "name": _name(erp) if erp else "",
                "data": data.get("name"),
                "rows": data.get("rows"),
                "question": spec.get("question"),
                "purpose": spec.get("intended_use"),
                "compares": _compared(erp) if erp else [],
                "problem": c["problem"],
            }
        )
    return out


async def _chosen(
    db: AsyncSession, principal: Principal, workspace: Workspace, body: ChosenIn
) -> tuple[list[Json], list[Json]]:
    """(the studies chosen, in the order named; the approved ones of the same comparison that are
    not among them)."""
    asked = {(x.object_id, x.version): x.name.strip() for x in body.studies}
    if len({x.object_id for x in body.studies}) != len(body.studies):
        raise APIError(422, "SAME_STUDY_TWICE", "Each study is chosen once")
    if len({n.casefold() for n in asked.values()}) != len(asked):
        raise APIError(422, "SAME_NAME_TWICE", "Give each study a name of its own")
    held = await _candidates(db, principal, workspace.project_id)
    by_ref = {(c["object_id"], c["version"]): c for c in held}
    if missing := [name for ref, name in asked.items() if ref not in by_ref]:
        raise APIError(
            404, "STUDY_NOT_APPROVED",
            f"No approved study of yours: {', '.join(missing)}. A study is chosen once its "
            "package was approved for writing.",
        )  # fmt: skip
    chosen = [{**by_ref[ref], "name": name} for ref, name in asked.items()]
    if bad := next((c for c in chosen if c["problem"]), None):
        raise APIError(422, "PACKAGE_NOT_WRITABLE", f"{bad['name']}: {bad['problem']}")
    erps = [c["built"][0] for c in chosen]
    others = [
        {**c, "name": _name(c["built"][0])}
        for c in held
        if (c["object_id"], c["version"]) not in asked
        and c["built"]
        and studies.same_comparison(c["built"][0], erps)
    ]
    return chosen, others


async def checked(
    db: AsyncSession, principal: Principal, workspace: Workspace, body: ChosenIn
) -> Json:
    chosen, others = await _chosen(db, principal, workspace, body)
    erps = {c["name"]: c["built"][0] for c in chosen}
    counts: dict[str, list[str]] = {}
    for name, erp in erps.items():
        for said in _compared(erp):
            counts.setdefault(said, []).append(name)
    return {
        "problems": studies.shared_problems(erps),
        "shared": [{"compares": k, "studies": v} for k, v in counts.items()],
        "left_out": [
            {"object_id": c["object_id"], "version": c["version"], "name": c["name"],
             "title": c["package"]["title"], "project": c["project"].name}
            for c in others
        ],
    }  # fmt: skip


async def documents(
    db: AsyncSession, principal: Principal, workspace: Workspace, body: StudiesIn
) -> tuple[tuple[Json, Json, Json], list[Json], Json]:
    """(the three documents of the paper, the plan files the studies locked, what the record says
    the documents were built from)."""
    chosen, others = await _chosen(db, principal, workspace, body)
    reasons = {(x.object_id, x.version): x.reason.strip() for x in body.left_out}
    if silent := [c["name"] for c in others if not reasons.get((c["object_id"], c["version"]))]:
        raise APIError(
            422, "LEFT_OUT_REASON_REQUIRED",
            f"Say why {', '.join(silent)} is not in the paper: it is approved and tests the same "
            "comparison",
        )  # fmt: skip
    choice = {
        "question": body.question.strip(),
        "purpose": body.purpose.strip(),
        "reason": body.reason.strip(),
        "left_out": [
            {"name": c["name"], "reason": reasons[c["object_id"], c["version"]]} for c in others
        ],
    }
    parts = [
        studies.Study(c["name"], *c["built"], package_sha256=c["package"]["sha256"]) for c in chosen
    ]
    try:
        made = studies.combine(parts, choice, generated_at=datetime.now(UTC))
    except bridge.BridgeRefused as error:
        raise APIError(422, "STUDIES_NOT_WRITABLE", str(error)) from error
    plans = [
        plan
        for c, part in zip(chosen, parts, strict=True)
        for plan in bridge.locked_plans(c["package"]["files"], part.name, part.ids)
    ]
    names = "; ".join(
        f"{c['name']}: {c['object_id']} v{c['version']} {c['package']['sha256']}" for c in chosen
    )
    return made, plans, {"packages": names}
