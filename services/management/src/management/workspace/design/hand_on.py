"""What Experimental Design hands on to Execution: a family of locked designs, as one object.

The unit is the family: the designs of the hypotheses one input document handed on together, read
together once their results are in (Holm across them), sharing the sealed rows opened once. A
design made with no family (one hypothesis, or a question with no hypothesis) is a family of one.

The ``design.handed`` object holds, for each member, the locked Protocol with its lock hash and
the run function checked against it, and for the family the data version they all read and how
they are combined. Its members are the plans that are locked: a hypothesis with none is named
as a limitation and still counts in the correction. Every Protocol still has the hash it was locked
with, all read the same data version, and each run function is the one the dry run checked: a family
Execution could not run as planned is refused here, by name, not found out later. A new hand-on of
the same family is a new version of the same object."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_design.check import sha256
from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol
from logos_design.reading import left_out
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import objects, runs
from management.workspace.design import service
from management.workspace.models import StudyRecord, Workspace

HANDED = "design.handed"


async def _locked(db: AsyncSession, project_id: UUID, design: service.Design) -> dict[str, Any]:
    committed = design.committed
    # a version made after the lock takes nothing from the locked one, whatever became of it
    if committed is None:
        raise APIError(
            409, "NOT_LOCKED", f"{design.title} is {design.status}: lock it before handing it on"
        )
    row = await objects.creation(db, project_id, design.object_id, committed["version"])
    assert row is not None
    stored = row.payload["data"]
    protocol = Protocol.model_validate(stored["protocol"])
    if lock_hash(protocol) != stored["lock_hash"]:
        raise APIError(
            409, "LOCK_BROKEN", f"{design.title} differs from what was locked: lock it again"
        )
    code = service.locked_source(design, protocol)
    if code is None:
        raise APIError(
            409, "RUN_FUNCTION_CHANGED",
            f"{design.title}: the run function is not the one the dry run checked; run the dry "
            "run again and lock the design again",
        )  # fmt: skip
    hypothesis = protocol.question.hypothesis or {}
    # a question designed as itself, with no input around it, is the family's one member
    member = hypothesis.get("id") or "Q1"
    fam = protocol.family
    me = next((m for m in fam.members if m.id == member), None) if fam else None
    return {
        "design_id": design.object_id,
        "version": committed["version"],
        "title": design.title,
        "member": member,
        "kind": hypothesis.get("kind", "hypothesis"),
        "primary": True if me is None else me.primary,
        "level": protocol.level,
        "lock_hash": stored["lock_hash"],
        "self_approved": bool(committed.get("self_approved")),
        **({"final_check": stored["final_check"]} if stored.get("final_check") else {}),
        "protocol": stored["protocol"],
        "run_source": code,
        "run_sha256": sha256(code),
        "data_workspace_id": design.data_workspace_id,
    }


async def family_members(db: AsyncSession, workspace: Workspace, key: str) -> list[service.Design]:
    """The designs of family ``key``: those made from one input document, or the one design
    whose id is ``key`` when it was made alone."""
    designs = await service.designs_of(db, workspace.id)
    members = service.family_of(designs, key)
    if not members:
        members = [d for d in designs if d.object_id == key and d.family_key is None]
    if not members:
        raise APIError(404, "NOT_FOUND", "No such family: the list of designs names each")
    return members


async def ready(
    db: AsyncSession, workspace: Workspace, key: str
) -> tuple[list[dict[str, Any]], list[Protocol]]:
    """The locked members of a family, which are handed on, each with its plan."""
    members = await family_members(db, workspace, key)
    members = [d for d in members if not d.closed] or members
    # with none locked, the first says so
    chosen = [d for d in members if d.committed is not None] or members[:1]
    locked = [await _locked(db, workspace.project_id, d) for d in chosen]
    protocols = [Protocol.model_validate(m["protocol"]) for m in locked]
    asked = {p.question.family and p.question.family.key for p in protocols}
    if len({p.data.clean_sha256 for p in protocols}) != 1 or len(asked) != 1:
        raise APIError(
            409, "FAMILY_DATA_DIFFERS",
            "The designs of the family were locked on different versions of their data or their "
            "question: lock them all again on the newest",
        )  # fmt: skip
    return locked, protocols


async def hand_on(
    db: AsyncSession, app_state, workspace: Workspace, key: str, *, actor_user_id: UUID
) -> StudyRecord:
    locked, protocols = await ready(db, workspace, key)
    data = protocols[0].data
    body = {
        "family_key": key,
        "combine": next((p.family.combine for p in protocols if p.family is not None), None),
        "members": locked,
        "data": {
            "workspace_id": data.workspace_id,
            "clean_version_id": data.clean_version_id,
            "clean_sha256": data.clean_sha256,
            "publication_id": data.publication_id,
            "sealed": None if data.sealed is None else data.sealed.model_dump(mode="json"),
        },
    }
    await runs.ensure_open(
        db, app_state, workspace, actor_user_id=actor_user_id, title="Hand off to Execution"
    )
    existing = await db.scalar(
        select(StudyRecord.object_id)
        .where(
            StudyRecord.workspace_id == workspace.id,
            StudyRecord.object_kind == HANDED,
            StudyRecord.version == 1,
            StudyRecord.payload["data"]["family_key"].as_string() == key,
        )
        .limit(1)
    )
    titles = ", ".join(m["member"] for m in locked)
    return await objects.create_object(
        db, workspace, object_kind=HANDED, object_id=existing, data=body, status="committed",
        actor_kind="user", actor_user_id=actor_user_id,
        based_on=[objects.ref(service.KIND, m["design_id"], m["version"]) for m in locked],
        summary=f"Handed on to Execution: the family {titles}, locked, on one data version. "
        f"{left_out(protocols) or ''}".rstrip(),
    )  # fmt: skip


def preview(data: dict[str, Any]) -> dict[str, Any]:
    """What a Project Manager reads of a family before approving its link to Execution."""
    return {
        "family_key": data.get("family_key"),
        "combine": data.get("combine"),
        "clean_sha256": (data.get("data") or {}).get("clean_sha256"),
        "sealed": (data.get("data") or {}).get("sealed"),
        "members": [
            {
                "member": m.get("member"),
                "title": m.get("title"),
                "kind": m.get("kind"),
                "level": m.get("level"),
                "primary": m.get("primary"),
                "lock_hash": m.get("lock_hash"),
                **({"note": objects.OWN_APPROVAL} if m.get("self_approved") else {}),
            }
            for m in data.get("members") or []
        ],
    }
