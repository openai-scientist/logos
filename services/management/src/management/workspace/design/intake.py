"""Verify an accepted Workspace link and adapt its research snapshot to design input."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from logos_question import design_input
from logos_question.objects import Handed
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.governance import ensure_publication_use
from management.datasets.models import DatasetVersion
from management.workspace import kinds, links, objects, products, runs
from management.workspace.models import StudyRecord, Workspace


@dataclass(frozen=True)
class ApprovedInput:
    document: dict[str, Any]
    provenance: dict[str, Any]
    refs: list[dict[str, Any]]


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
        raise APIError(409, "HANDOFF_UNAVAILABLE", "Select one approved handoff hash")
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
    result["hypotheses"] = [_read_as_prediction(h, document) for h in result["hypotheses"]]
    review = document.get("critique") or {}
    if (
        (document.get("readiness") or {}).get("level") != "handoff"
        or not (
            review.get("state") == "done"
            or (review.get("state") == "repaired" and review.get("repair_note"))
        )
        or not review.get("basis_sha256")
    ):
        raise APIError(
            409, "HANDOFF_NOT_READY", "Design input requires independent review and readiness"
        )
    source = await db.get(Workspace, link.workspace_id)
    if not await _current(db, source, snapshot):
        raise APIError(409, "HANDOFF_STALE", "The study changed. Publish and approve it again.")
    data = await _verified_data(db, workspace, snapshot, result["data"])
    question_ref = objects.ref("question.handed", item["object_id"], item["version"])
    data_ref = objects.ref("data.handoff", data.object_id, data.version)
    source_run = await runs.run_of(db, source.id, transfer["source"]["run_id"])
    conditions = list(
        dict.fromkeys(
            source_run.data.get("conditions", []) + transfer["decision"].get("conditions", [])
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
    )


def _read_as_prediction(h: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    """An association tested as a prediction, in the terms of that test. Its sign is not one of the
    measure ("fewer absences, higher score" expects a better prediction too), and its size is in
    another unit: kept in the words of what was asked, never offered as the size of the plan."""
    asked = h.get("asked") or {}
    if h.get("question_type") != "predict" or asked.get("claim_kind") != "associate":
        return h
    if h.get("direction") != "no_difference":
        h = {**h, "direction": "increase"}
    if (size := asked.get("sesoi")) is not None:
        handed = next((x for x in document.get("hypotheses") or [] if x["id"] == h["id"]), {})
        unit = (handed.get("sesoi") or {}).get("metric") or "in its own measure"
        contrast = asked.get("contrast") or "The association"
        asked = {k: v for k, v in asked.items() if k != "sesoi"}
        asked["contrast"] = f"{contrast} (the size that matters there: {size:g} {unit})"
        h = {**h, "asked": asked, "sesoi_suggestion": None}
    return h


#: the data fields the platform fills from its own records, never from who writes the input
PLATFORM_DATA = ("workspace_id", "clean_version_id", "sha256", "rows")
#: what a snapshot's data says once Data published a corrected version in its place
REPLACED = (
    "Data published a corrected version since: a plan made here reads the corrected one by itself, "
    "with the same question and size. Nobody attaches it or approves it again."
)


async def pinned_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed
) -> dict[str, Any] | None:
    """The data version the snapshot was built on, read from the platform's records: the data
    handoff the snapshot pins and the publication it names, with its ``status`` (``active``
    until Data publishes another in its place). None when the snapshot pins none."""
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
    return {
        "workspace_id": binding.workspace_id,
        "clean_version_id": published_id,
        "sha256": version.sha256,
        "rows": version.row_count,
        "columns": list(version.column_names),
        "status": version.status,
    }


async def _with_pinned_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, fields: dict[str, Any]
) -> dict[str, Any]:
    """``fields`` with the data version, hash and rows of the snapshot's data handoff where they
    are left out: the platform fills them, so nobody types an id. A value given is kept and
    checked against the records like the rest."""
    pinned = await pinned_data(db, workspace, snapshot)
    given = fields.get("data", {})
    if pinned is None or not isinstance(given, dict):
        return fields
    return {**fields, "data": {**{key: pinned[key] for key in PLATFORM_DATA}, **given}}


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
    version = await db.get(DatasetVersion, UUID(published_id))
    if (
        version is None
        or version.kind != "published"
        or version.status == "withdrawn"
        or version.sha256 != data["sha256"]
        or version.row_count != data["rows"]
        or (manifest is not None and manifest["result"].get("dataset_sha256") != version.sha256)
    ):
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            "Input does not match the publication: leave data.sha256 and data.rows out "
            "and the platform fills them",
        )  # fmt: skip
    if {column["name"] for column in data["dictionary"]} - set(version.column_names):
        raise APIError(409, "INPUT_DATA_MISMATCH", "The dictionary names unpublished columns")
    await ensure_publication_use(db, workspace.project_id, version)
    return row


async def _current(db: AsyncSession, source: Workspace | None, snapshot: Handed) -> bool:
    check = kinds.kind_of(source.kind).handoff_current if source is not None else None
    return check is not None and await check(db, source, snapshot)


async def snapshot_current(db: AsyncSession, link: StudyRecord, snapshot: Handed) -> bool:
    """Whether the study still is what ``snapshot`` describes, so a design can be made from it."""
    return await _current(db, await db.get(Workspace, link.workspace_id), snapshot)


async def still_current(
    db: AsyncSession, workspace: Workspace, provenance: dict, *, lock_source: bool = False
) -> bool:
    try:
        link, snapshots = await received(db, workspace, provenance["link_id"])
    except APIError as error:
        if error.status_code not in (404, 409):
            raise
        return False
    source = await db.get(Workspace, link.workspace_id, with_for_update=lock_source)
    for snapshot in snapshots:
        if snapshot.document_sha256 == provenance["document_sha256"]:
            return await _current(db, source, snapshot)
    return False
