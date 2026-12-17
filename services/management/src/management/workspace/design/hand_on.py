"""What Experimental Design hands on to Execution: a family of locked designs, as one object.

The unit is the family: the designs of the hypotheses one input document handed on together, read
together once their results are in (Holm across them), sharing the sealed rows opened once. A
design made with no family (one hypothesis, or a question with no hypothesis) is a family of one.

The ``design.handed`` object holds, for each member, the locked Protocol with its lock hash and
the run function checked against it, and for the family the data version they all read and how
they are combined. It is written only when every member is locked, every Protocol still has the
hash it was locked with, all read the same data version, and each run function is the one the
dry run checked: a family Execution could not run as planned is refused here, by name, not found
out later. A new hand-on of the same family is a new version of the same object."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_design.check import sha256
from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol
from logos_design.runfn import source as platform_source
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import objects, runs
from management.workspace.design import service
from management.workspace.models import StudyRecord, Workspace

HANDED = "design.handed"


def _run_source(design: service.Design, protocol: Protocol) -> str | None:
    """The run function the dry run checked for the locked plan: the design's own, else the
    platform's; None when neither is that one."""
    wanted = protocol.run_function_sha256
    for candidate in (design.run_source, platform_source(protocol)):
        if candidate is not None and (wanted is None or sha256(candidate) == wanted):
            return candidate
    return None


async def _locked(db: AsyncSession, project_id: UUID, design: service.Design) -> dict[str, Any]:
    committed = design.committed
    if committed is None or design.status != "committed":
        raise APIError(
            409, "NOT_LOCKED", f"{design.title} is {design.status}: lock it before handing it on"
        )
    row = await objects.creation(db, project_id, design.object_id, committed["version"])
    assert row is not None
    stored = row.payload["data"]
    protocol = Protocol.model_validate(stored["protocol"])
    if lock_hash(protocol) != stored["lock_hash"]:
        raise APIError(
            409, "LOCK_BROKEN", f"{design.title}: the locked Protocol no longer has its hash"
        )
    code = _run_source(design, protocol)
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
        raise APIError(404, "NOT_FOUND", "No design of this family in the Workspace")
    return members


async def hand_on(
    db: AsyncSession, app_state, workspace: Workspace, key: str, *, actor_user_id: UUID
) -> StudyRecord:
    from management.workspace.design.researcher import pending_requests

    if pending := await pending_requests(db, workspace.id):
        raise APIError(
            409,
            "DESIGN_REQUEST_OPEN",
            "Resolve or limit the pending Design requests: " + ", ".join(pending) + ".",
        )
    members = await family_members(db, workspace, key)
    family = members[0].question.family
    if family is not None:
        designed = {(d.question.hypothesis or {}).get("id") for d in members}
        missing = [m.id for m in family.members if m.primary and m.id not in designed]
        if missing:
            raise APIError(
                409, "FAMILY_INCOMPLETE",
                f"The family is read together: design and lock {', '.join(missing)} too, or "
                "make it a separate question in the family part before handing it on",
            )  # fmt: skip
    locked = [await _locked(db, workspace.project_id, d) for d in members]
    datas = {Protocol.model_validate(m["protocol"]).data.clean_sha256 for m in locked}
    if len(datas) != 1:
        raise APIError(
            409, "FAMILY_DATA_DIFFERS",
            "The designs of the family read different data versions: refresh them on one "
            "version and lock them again",
        )  # fmt: skip
    first = Protocol.model_validate(locked[0]["protocol"])
    data = first.data
    body = {
        "family_key": key,
        "combine": first.family.combine if first.family is not None else None,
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
        db, app_state, workspace, actor_user_id=actor_user_id, title="Hand on to Execution"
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
        summary=f"Handed on to Execution: the family {titles}, locked, on one data version.",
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
            }
            for m in data.get("members") or []
        ],
    }
