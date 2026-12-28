"""Verify an accepted Workspace link and adapt its research snapshot to design input."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from logos_design.critique import NOT_INDEPENDENT
from logos_design.model import DataFacts, DataLimit, FamilyFacts, FamilyMember
from logos_question import design_input
from logos_question.objects import Handed
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.governance import ensure_publication_use
from management.datasets.models import DatasetVersion
from management.workspace import kinds, links, objects, products, runs
from management.workspace.data_use import require_usable, use_of
from management.workspace.models import StudyRecord, Workspace

UNREVIEWED = f"{NOT_INDEPENDENT}: the question, as it was handed on."


@dataclass(frozen=True)
class ApprovedInput:
    document: dict[str, Any]
    provenance: dict[str, Any]
    refs: list[dict[str, Any]]
    family: FamilyFacts | None


def family_of(document: dict[str, Any], sha256: str) -> FamilyFacts | None:
    """The hypotheses a snapshot handed on together, the same for each plan of them; None when
    one came alone. A rival is told apart by the checks of the others' plans: it is no primary
    test, and its own plan explores."""
    members = [
        FamilyMember(id=h["id"], statement=h["statement"], primary=not h.get("rival"))
        for h in design_input.targets(document).values()
    ]
    return FamilyFacts(key=sha256[:16], members=members) if len(members) > 1 else None


async def received(
    db: AsyncSession, workspace: Workspace, link_id: str
) -> tuple[StudyRecord, list[Handed]]:
    link = await links.current(db, workspace.project_id, link_id)
    if link.payload["data"]["target"]["workspace_id"] != str(workspace.id):
        raise APIError(404, "NOT_FOUND", "Design handoff was not found")
    if link.status != links.ACCEPTED:
        raise APIError(409, "HANDOFF_NOT_ACCEPTED", "The design link has not been accepted")
    return link, await links.question_snapshots(db, workspace.project_id, link)


async def build_input(
    db: AsyncSession, workspace: Workspace, link_id: str, sha256: str, fields: dict[str, Any]
) -> ApprovedInput:
    link, snapshots = await received(db, workspace, link_id)
    transfer = link.payload["data"]
    approved = [
        (snapshot, item)
        for snapshot, item in zip(snapshots, transfer["decision"]["approved_items"], strict=True)
        if snapshot.document_sha256 == sha256
    ]
    if len(approved) != 1:
        there = ", ".join(s.document_sha256 for s in snapshots) or "none"
        raise APIError(
            409, "HANDOFF_UNAVAILABLE", f"No approved snapshot {sha256} on this link: {there}"
        )
    snapshot, item = approved[0]
    fields = await _with_pinned_data(db, workspace, snapshot, fields)
    try:
        result = design_input.build(
            snapshot, fields, at=datetime.fromisoformat(transfer["response"]["at"])
        )
    except design_input.InputRefused as error:
        status = 409 if error.code == "INPUT_INCOMPLETE" else 422
        raise APIError(status, error.code, str(error)) from error
    document = snapshot.document or {}
    review = document.get("critique") or {}
    reviewed = review.get("state") in ("done", "repaired") and review.get("basis_sha256")
    source = await db.get(Workspace, link.workspace_id)
    if not await _current(db, source, snapshot):
        raise APIError(409, "HANDOFF_STALE", "The study changed. Publish and approve it again.")
    data = await _verified_data(db, workspace, snapshot, result["data"])
    question_ref = objects.ref("question.handed", item["object_id"], item["version"])
    data_ref = objects.ref("data.handoff", data.object_id, data.version)
    source_run = await runs.run_of(db, source.id, transfer["source"]["run_id"])
    conditions = list(
        dict.fromkeys(
            ([] if reviewed else [UNREVIEWED])
            + source_run.data.get("conditions", [])
            + transfer["decision"].get("conditions", [])
        )
    )
    return ApprovedInput(
        result,
        {
            "link_id": link_id,
            "link_version": link.version,
            "document_sha256": sha256,
            "question": question_ref,
            "data": data_ref,
            "conditions": conditions,
        },
        [question_ref, data_ref, objects.ref(links.LINK, link_id, link.version)],
        family_of(document, sha256),
    )


def with_conditions(data: DataFacts, approved: ApprovedInput) -> DataFacts:
    """The data with what the question was handed on with as its first limitations."""
    first = [
        DataLimit(id=f"handoff-condition-{i}", kind="handoff_condition", text=text)
        for i, text in enumerate(approved.provenance["conditions"], start=1)
    ]
    return data.model_copy(update={"limitations": [*first, *data.limitations]})


#: the data fields the platform fills from its own records, never from who writes the input
PLATFORM_DATA = ("workspace_id", "clean_version_id", "sha256", "rows", "source", "dictionary")
#: what a snapshot's data says once Data published a corrected version in its place
REPLACED = (
    "Data published a corrected version since: a plan made here reads the corrected one by itself, "
    "with the same question and size. Nobody attaches it or approves it again."
)


async def pinned_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed
) -> dict[str, Any] | None:
    """The data version the snapshot was built on, read from the platform's records: the data
    handoff the snapshot pins and the publication it names, with its ``status`` (``in_use``
    until Data publishes another in its place or withdraws it). None when the snapshot pins none."""
    binding = snapshot.data_handoff
    if binding is None:
        return None
    row = await objects.creation(db, workspace.project_id, binding.object_id, binding.version)
    published_id = row.payload["data"].get("dataset_version_id") if row is not None else None
    if row is None or row.object_kind != "data.handoff" or not published_id:
        return None
    version = await db.get(DatasetVersion, UUID(published_id))
    if version is None:
        return None
    contract = row.payload["data"].get("research_contract") or {}
    return {
        "workspace_id": binding.workspace_id,
        "clean_version_id": published_id,
        "sha256": version.sha256,
        "rows": version.row_count,
        "source": (contract.get("context") or {}).get("domain")
        or (contract.get("dataset_version") or {}).get("source"),
        "columns": list(version.column_names),
        "dictionary": _dictionary(row.payload["data"], version.column_names),
        "status": use_of(version),
    }


def _dictionary(handed: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    """The published columns in Data's own words. What each may be used for, and its type, the
    plan reads from the publication itself (``facts.published_input``)."""
    contract = handed.get("research_contract") or {}
    known = (handed.get("facts") or contract.get("facts") or {}).get("known_before") or {}
    said = {m["column"]: m for m in contract.get("dictionary") or []}
    return [
        {"name": n, "meaning": said.get(n, {}).get("meaning") or "Not recorded by Data",
         "unit": said.get(n, {}).get("unit"), "kind": "unknown",
         "role": "other",
         "measured": "after_time_zero" if known.get(n) is False else "unknown"}
        for n in names
    ]  # fmt: skip


async def _with_pinned_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, fields: dict[str, Any]
) -> dict[str, Any]:
    """``fields`` with what the platform's records hold where they are left out, so nobody types
    it again: the data version, hash and rows, the source, the unit and the columns. A value
    given is kept, and an id or hash is checked against the records like the rest."""
    pinned = await pinned_data(db, workspace, snapshot)
    given = fields.get("data", {})
    if pinned is None or not isinstance(given, dict):
        return fields
    unit = ((snapshot.document or {}).get("question") or {}).get("unit") or None
    held = {k: pinned[k] for k in PLATFORM_DATA} | {"unit": unit}
    return {**fields, "data": {**{k: v for k, v in held.items() if v is not None}, **given}}


async def _verified_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, data: dict[str, Any]
) -> StudyRecord:
    binding = snapshot.data_handoff
    if binding is None:
        raise APIError(409, "INPUT_DATA_MISMATCH", "The snapshot has no pinned data handoff")
    row = await objects.creation(db, workspace.project_id, binding.object_id, binding.version)
    if (
        row is None
        or row.object_kind != "data.handoff"
        or str(row.workspace_id) != binding.workspace_id
    ):
        raise APIError(409, "INPUT_DATA_MISMATCH", "The pinned data handoff is missing")
    manifest = products.verified(row)
    if binding.product_sha256 and (
        manifest is None or binding.product_sha256 != manifest["sha256"]
    ):
        raise APIError(409, "PRODUCT_INTEGRITY", "The pinned data handoff hash changed")
    published_id = row.payload["data"].get("dataset_version_id")
    if data["workspace_id"] != binding.workspace_id or data["clean_version_id"] != published_id:
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            "Use the data version pinned by the snapshot: leave data.workspace_id and "
            "data.clean_version_id out and the platform fills them",
        )  # fmt: skip
    version = require_usable(await db.get(DatasetVersion, UUID(published_id)), "design")
    if (
        version.kind != "published"
        or version.sha256 != data["sha256"]
        or version.row_count != data["rows"]
        or (manifest is not None and manifest["result"].get("dataset_sha256") != version.sha256)
    ):
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            "Input does not match the publication: leave data.sha256 and data.rows out "
            "and the platform fills them",
        )  # fmt: skip
    if absent := {c["name"] for c in data["dictionary"]} - set(version.column_names):
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            f"The dictionary names columns that were not published: {', '.join(sorted(absent))}",
        )  # fmt: skip
    await ensure_publication_use(db, workspace.project_id, version)
    return row


async def _current(
    db: AsyncSession, source: Workspace | None, snapshot: Handed, *, data: bool = True
) -> bool:
    check = kinds.kind_of(source.kind).handoff_current if source is not None else None
    return check is not None and await check(db, source, snapshot, data=data)


async def still_current(
    db: AsyncSession, workspace: Workspace, provenance: dict, *, reads: str | None = None,
    lock_source: bool = False,
) -> bool:  # fmt: skip
    """Whether the question handed on still stands. ``reads``: the data version the plan reads;
    when it followed Data to a later one than the question was handed on with, what became of
    the question's own no longer matters to it."""
    try:
        link, snapshots = await received(db, workspace, provenance["link_id"])
    except APIError as error:
        if error.status_code not in (404, 409):
            raise
        return False
    source = await db.get(Workspace, link.workspace_id, with_for_update=lock_source)
    for snapshot in snapshots:
        if snapshot.document_sha256 == provenance["document_sha256"]:
            pinned = await pinned_data(db, workspace, snapshot)
            followed = reads is not None and pinned and pinned["clean_version_id"] != reads
            return await _current(db, source, snapshot, data=not followed)
    return False
