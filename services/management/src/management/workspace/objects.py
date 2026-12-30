"""Objects of the Study Record: their shared life, the inputs that pin them, and what follows.

Every object goes draft → proposed (with a preview of its impact) → approved or committed →
superseded, or proposed → rejected. Nothing is overwritten: each step is a new record, and a step
the life does not allow is refused. When a newer version of an object is approved or committed,
the older ones are superseded, and every input pinned to an older version and every object built
on one (and on those, down the graph) is marked stale in its own Workspace. Nothing re-runs.

An external input is an object of the Workspace that pins it, labelled unverified; the label
follows every object built on it.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_data.product import ProductDraft
from logos_design.ceiling import OFFICIAL
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import plain
from management.workspace.models import StudyRecord, Workspace, WorkspaceInput
from management.workspace.record import MARK, append_record, core_id

#: said wherever an approval is shown whose approver did the work
OWN_APPROVAL = (
    "Who approved this also did the work: the approval is not an independent check of it."
)


def own_approval(approver: UUID, *made_by: Any) -> bool:
    """Whether ``approver`` did the work they approve. Only a Project Manager approves, and one
    may always approve their own work: it is recorded and said, never refused."""
    return str(approver) in {str(x) for x in made_by}


#: The object a published version hands on: its research contract, committed in the Workspace's
#: Study Record so another Workspace (a question Workspace) can pin it once a link is approved
#: and accepted. One per dataset of the Workspace, a new version at each publication. The
#: Workspace states facts; the Workspace that pins it decides what they mean.
DATA_HANDOFF = "data.handoff"

EXTERNAL = "external source, not checked"
ALLOWED = {
    None: {"draft", "proposed", "committed"},
    "draft": {"proposed"},
    "proposed": {"approved", "rejected"},
    "approved": {"superseded"},
    "committed": {"superseded"},
}
STATUS_TEXT = {
    "draft": "draft",
    "proposed": "proposed",
    "approved": "approved",
    "committed": "committed",
    "rejected": "rejected",
    "superseded": "superseded",
}
#: Kinds whose committed version is final: no new version, no change of life. The blind
#: analysis of the critic is locked before it reads the assistant's work; to run it again is
#: to make a new one.
FROZEN = ("critic.blind_analysis",)
FROZEN_TEXT = "A committed blind analysis is never changed; run the critique again for a new one"
REQUEST_NAMES = {
    "data_issue": "data issue",
    "data_request": "data request",
    "scope_change": "scope change",
    "design_deviation": "design deviation",
    # the kinds of requests recorded before the core was English only
    "xin_du_lieu": "data request",
    "doi_pham_vi": "scope change",
    "sai_lech_thiet_ke": "design deviation",
}
REQUEST_KINDS = tuple(REQUEST_NAMES)

# The impact of a request is the target stage's to tell: (target kind, request kind) → a
# function of (target workspace, request payload) that returns the preview.
ImpactPreview = Callable[[Workspace, Mapping[str, Any]], Mapping[str, Any]]
IMPACT_PREVIEWS: dict[tuple[str, str], ImpactPreview] = {}


def register_impact_preview(target_kind: str, request_kind: str, preview: ImpactPreview) -> None:
    IMPACT_PREVIEWS[(target_kind, request_kind)] = preview


def ref(kind: str | None, object_id: str, version: int | None) -> dict[str, Any]:
    return {"kind": kind, "id": object_id, "version": version}


async def named_in(db: AsyncSession, study_id: UUID, text: str) -> list[dict[str, Any]]:
    """The objects of the study whose id, whole or before its Workspace (``core_id``), stands in
    ``text`` as a word of its own, each at its latest version."""
    rows = await db.execute(
        select(StudyRecord.object_id, func.max(StudyRecord.object_kind),
               func.max(StudyRecord.version))
        .where(StudyRecord.study_id == study_id, StudyRecord.object_id != "")
        .group_by(StudyRecord.object_id).order_by(StudyRecord.object_id)
    )  # fmt: skip
    return [
        ref(kind, found, version) for found, kind, version in rows
        if any(x in text and re.search(rf"(?<![\w-]){re.escape(x)}(?![\w{MARK}-])", text)
               for x in (found, core_id(found)))
    ]  # fmt: skip


async def creation(
    db: AsyncSession, study_id: UUID, object_id: str, version: int, *, any_run: bool = False
):
    """The record that created ``object_id`` at ``version``, or None. ``any_run``: made in another
    Run of the Workspace too, for what holds across Runs."""
    return await db.scalar(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == study_id,
            StudyRecord.object_id == object_id,
            StudyRecord.version == version,
        )
        .order_by(StudyRecord.created_at.asc(), StudyRecord.seq.asc())
        .limit(1)
        .execution_options(include_all_runs=any_run)
    )


async def status_of(db: AsyncSession, study_id: UUID, object_id: str, version: int) -> str | None:
    rows = await db.scalars(
        select(StudyRecord.status)
        .where(
            StudyRecord.study_id == study_id,
            StudyRecord.object_id == object_id,
            StudyRecord.version == version,
            StudyRecord.status.is_not(None),
        )
        .order_by(StudyRecord.created_at.asc(), StudyRecord.seq.asc())
    )
    statuses = list(rows)
    return statuses[-1] if statuses else None


async def latest_version(db: AsyncSession, study_id: UUID, object_id: str) -> int | None:
    return await db.scalar(
        select(func.max(StudyRecord.version)).where(
            StudyRecord.study_id == study_id, StudyRecord.object_id == object_id
        )
    )


async def lookup(db: AsyncSession, study_id: UUID, object_id: str) -> dict[str, Any] | None:
    """The current version of an object, the latest approved or committed one: its kind,
    version and ``based_on``. None when no version is official: a draft or a proposal is not
    yet evidence of anything."""
    latest = await latest_version(db, study_id, object_id) or 0
    for version in range(latest, 0, -1):
        if await status_of(db, study_id, object_id, version) in OFFICIAL:
            row = await creation(db, study_id, object_id, version)
            return {
                "id": object_id,
                "kind": row.object_kind,
                "version": version,
                "based_on": row.based_on,
                "workspace_id": str(row.workspace_id),
                "labels": row.labels,
            }
    return None


async def _inherited_labels(
    db: AsyncSession, study_id: UUID, based_on: Iterable[Mapping[str, Any]]
) -> list[str]:
    labels: set[str] = set()
    for item in based_on:
        if item.get("version") is None:
            continue
        row = await creation(db, study_id, str(item.get("id")), int(item["version"]))
        if row is not None:
            labels.update(row.labels)
    return sorted(labels)


async def create_object(
    db: AsyncSession,
    workspace: Workspace,
    *,
    object_kind: str,
    data: Mapping[str, Any],
    status: str,
    actor_kind: str,
    actor_user_id: UUID | None,
    actor_label: str | None = None,
    based_on: Iterable[Mapping[str, Any]] = (),
    refs: Iterable[Mapping[str, Any]] = (),
    labels: Iterable[str] = (),
    object_id: str | None = None,
    summary: str | None = None,
    product: ProductDraft | None = None,
) -> StudyRecord:
    """A new object, or a new version of ``object_id``, in ``workspace``."""
    if status not in ALLOWED[None]:
        raise APIError(409, "LIFECYCLE_REFUSED", f"An object cannot start as {status}")
    based_on = [dict(item) for item in based_on]
    if object_id is None:
        object_id, version = str(uuid4()), 1
    else:
        first = await creation(db, workspace.project_id, object_id, 1)
        if first is None or first.workspace_id != workspace.id:
            raise APIError(409, "LIFECYCLE_REFUSED", "Only its own Workspace versions an object")
        if first.object_kind in FROZEN:
            raise APIError(409, "LIFECYCLE_REFUSED", FROZEN_TEXT)
        version = (await latest_version(db, workspace.project_id, object_id) or 0) + 1
    all_labels = sorted(
        set(labels) | set(await _inherited_labels(db, workspace.project_id, based_on))
    )
    payload: dict[str, Any] = {
        "summary": summary
        or f"New {plain.name(object_kind)}, version {version} ({STATUS_TEXT[status]}).",
        "data": dict(data),
    }
    if product is not None:
        from management.workspace import products

        previous = None
        if version > 1:
            previous = await creation(db, workspace.project_id, object_id, version - 1)
        prior = products.verified(previous) if previous is not None else None
        payload["product"] = await products.publication(
            db, workspace, product, kind=object_kind, product_id=object_id, version=version,
            previous={"version": version - 1, "sha256": prior["sha256"] if prior else None}
            if previous else None, actor_user_id=actor_user_id,
        )  # fmt: skip
    row = await append_record(
        db,
        workspace.id,
        kind=f"object.{status}",
        payload=payload,
        actor_kind=actor_kind,
        actor_user_id=actor_user_id,
        actor_label=actor_label,
        refs=refs,
        based_on=based_on,
        labels=all_labels,
        object_id=object_id,
        object_kind=object_kind,
        version=version,
        status=status,
    )
    if status in OFFICIAL:
        await _became_official(db, workspace.project_id, object_id, version, actor_user_id)
    return row


async def transition(
    db: AsyncSession,
    study_id: UUID,
    object_id: str,
    version: int,
    to: str,
    *,
    actor_kind: str,
    actor_user_id: UUID | None,
    actor_label: str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> StudyRecord:
    """The next step of an object's life; any other step, such as overwriting an approved
    object, is refused."""
    row = await creation(db, study_id, object_id, version)
    if row is None:
        raise APIError(404, "NOT_FOUND", "Object was not found")
    if row.object_kind in FROZEN:
        raise APIError(409, "LIFECYCLE_REFUSED", FROZEN_TEXT)
    current = await status_of(db, study_id, object_id, version)
    if to not in ALLOWED.get(current, set()):
        raise APIError(
            409,
            "LIFECYCLE_REFUSED",
            f"An object that is {current} cannot become {to}; nothing is overwritten",
        )
    step = await append_record(
        db,
        row.workspace_id,
        kind=f"object.{to}",
        payload={
            "summary": f"{plain.capital(plain.name(row.object_kind))}: {STATUS_TEXT[to]}.",
            **(payload or {}),
        },
        actor_kind=actor_kind,
        actor_user_id=actor_user_id,
        actor_label=actor_label,
        refs=[ref(row.object_kind, object_id, version)],
        object_id=object_id,
        object_kind=row.object_kind,
        version=version,
        status=to,
    )
    if to in OFFICIAL:
        await _became_official(db, study_id, object_id, version, actor_user_id)
    return step


async def _became_official(
    db: AsyncSession, study_id: UUID, object_id: str, version: int, actor_user_id: UUID | None
) -> None:
    """Supersede the older official versions and mark what was built on them stale."""
    newer = await creation(db, study_id, object_id, version)
    new_ref = ref(newer.object_kind, object_id, version)
    for older in range(1, version):
        if await status_of(db, study_id, object_id, older) in OFFICIAL:
            await transition(
                db,
                study_id,
                object_id,
                older,
                "superseded",
                actor_kind="user",
                actor_user_id=actor_user_id,
                payload={"by": new_ref},
            )
    pinned = await db.scalars(
        select(WorkspaceInput)
        .join(Workspace, Workspace.id == WorkspaceInput.workspace_id)
        .where(
            Workspace.project_id == study_id,
            WorkspaceInput.object_id == object_id,
            WorkspaceInput.version < version,
            WorkspaceInput.unpinned_at.is_(None),
        )
    )
    for item in pinned:
        old_ref = ref(newer.object_kind, object_id, item.version)
        await append_record(
            db,
            item.workspace_id,
            kind="input.stale",
            payload={
                "summary": (
                    f"There is a newer {plain.name(newer.object_kind)} than the one this Workspace "
                    "uses. Nothing reruns by itself."
                ),
                "input_id": str(item.id),
                "by": new_ref,
            },
            actor_kind="user",
            actor_user_id=actor_user_id,
            refs=[old_ref, new_ref],
        )
    await _mark_stale(db, study_id, [(object_id, v) for v in range(1, version)], new_ref)


async def _mark_stale(
    db: AsyncSession, study_id: UUID, upstream: list[tuple[str, int]], cause: dict[str, Any]
) -> None:
    """Every object built on ``upstream``, and on those in turn, gets one stale record for each
    object whose newer version ``cause`` is: an input replaced again marks nothing twice."""
    built = list(
        await db.scalars(
            select(StudyRecord).where(
                StudyRecord.study_id == study_id,
                StudyRecord.object_id.is_not(None),
                StudyRecord.kind.like("object.%"),
            )
        )
    )
    creations = [r for r in built if r.based_on]
    marked = {
        (r.object_id, r.version, (r.payload.get("by") or {}).get("id"))
        for r in built
        if r.kind == "object.stale"
    }
    seen: set[tuple[str, int]] = set()
    frontier = set(upstream)
    while frontier:
        reached = set()
        for row in creations:
            key = (row.object_id, row.version)
            if key in seen:
                continue
            if any((b.get("id"), b.get("version")) in frontier for b in row.based_on):
                seen.add(key)
                reached.add(key)
                if (*key, cause.get("id")) in marked:
                    continue  # already stale for this input; what is built on it is still read
                await append_record(
                    db,
                    row.workspace_id,
                    kind="object.stale",
                    payload={
                        "summary": (
                            f"{plain.capital(plain.name(row.object_kind))} is out of date: what it "
                            "rests on has a newer version. Nothing reruns by itself."
                        ),
                        "by": cause,
                    },
                    actor_kind="platform",
                    actor_user_id=None,
                    refs=[ref(row.object_kind, row.object_id, row.version), cause],
                    object_id=row.object_id,
                    object_kind=row.object_kind,
                    version=row.version,
                )
        frontier = reached


async def pin_input(
    db: AsyncSession,
    workspace: Workspace,
    *,
    actor_user_id: UUID,
    object_id: str | None = None,
    version: int | None = None,
    external: Mapping[str, Any] | None = None,
) -> WorkspaceInput:
    """Pin one version of another Workspace's object, or an external source."""
    if external is not None:
        made = await create_object(
            db,
            workspace,
            object_kind="external",
            data=external,
            status="committed",
            actor_kind="user",
            actor_user_id=actor_user_id,
            labels=[EXTERNAL],
            summary=f"External source: {external.get('title') or external.get('source')} "
            f"({EXTERNAL}).",
        )
        object_id, version, source, object_kind = made.object_id, 1, None, "external"
    else:
        if object_id is None or version is None:
            raise APIError(422, "INPUT_REQUIRED", "Pin an object and its version, or a source")
        row = await creation(db, workspace.project_id, object_id, version)
        if row is None:
            raise APIError(404, "NOT_FOUND", "Object was not found in this Study")
        if row.workspace_id == workspace.id:
            raise APIError(422, "OWN_OBJECT", "A Workspace reads its own objects without pins")
        source, object_kind = row.workspace_id, row.object_kind
    item = WorkspaceInput(
        id=uuid4(),
        workspace_id=workspace.id,
        object_id=object_id,
        version=version,
        source_workspace_id=source,
        external=external is not None,
        pinned_by=actor_user_id,
    )
    db.add(item)
    await append_record(
        db,
        workspace.id,
        kind="input.pinned",
        payload={
            "summary": f"This Workspace now uses: {plain.name(object_kind)}, version {version}.",
            "input_id": str(item.id),
            "source_workspace_id": None if source is None else str(source),
        },
        actor_kind="user",
        actor_user_id=actor_user_id,
        refs=[ref(object_kind, object_id, version)]
        + ([] if source is None else [ref("workspace", str(source), None)]),
    )
    return item


async def unpin_input(
    db: AsyncSession, workspace: Workspace, input_id: UUID, *, actor_user_id: UUID
) -> None:
    item = await db.get(WorkspaceInput, input_id)
    if item is None or item.workspace_id != workspace.id or item.unpinned_at is not None:
        raise APIError(404, "NOT_FOUND", "Input was not found")
    item.unpinned_at = datetime.now(UTC)
    await append_record(
        db,
        workspace.id,
        kind="input.unpinned",
        payload={"summary": "Unpinned an input.", "input_id": str(item.id)},
        actor_kind="user",
        actor_user_id=actor_user_id,
        refs=[ref(None, item.object_id, item.version)],
    )


async def readable(db: AsyncSession, workspace_id: UUID) -> str:
    """The objects a reader of ``workspace_id`` may open, by kind, newest kind first: the id of
    the newest of each kind and how many more there are; then the inputs it pins. Short, so
    a refusal that names them is never trimmed from the agent's history."""
    rows = await db.execute(
        select(StudyRecord.object_id, StudyRecord.object_kind, func.max(StudyRecord.seq))
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_id.is_not(None),
            StudyRecord.object_kind.is_not(None),
        )
        .group_by(StudyRecord.object_id, StudyRecord.object_kind)
        .order_by(func.max(StudyRecord.seq).desc())
    )
    kinds: dict[str, list[str]] = {}
    for object_id, kind, _ in rows:
        kinds.setdefault(kind, []).append(object_id)
    pairs = [
        f"{kind}: {ids[0]}" + (f" (+{len(ids) - 1} more)" if len(ids) > 1 else "")
        for kind, ids in kinds.items()
    ]
    pairs += [f"pinned input: {item.object_id}" for item in await active_inputs(db, workspace_id)]
    return "; ".join(dict.fromkeys(pairs))


async def active_inputs(db: AsyncSession, workspace_id: UUID) -> list[WorkspaceInput]:
    return list(
        await db.scalars(
            select(WorkspaceInput)
            .where(
                WorkspaceInput.workspace_id == workspace_id,
                WorkspaceInput.unpinned_at.is_(None),
            )
            .order_by(WorkspaceInput.pinned_at.asc())
        )
    )


async def create_request(
    db: AsyncSession,
    source: Workspace,
    target: Workspace,
    *,
    kind: str,
    message: str,
    based_on: Iterable[Mapping[str, Any]],
    actor_user_id: UUID,
    extra: Mapping[str, Any] | None = None,
    by_agent: str | None = None,
) -> StudyRecord:
    """A request back up the chain: proposed in the target's stream with the target's preview of
    its impact, and noted in the source's stream. ``extra``: what else the request carries (the
    evidence of a data issue). ``by_agent``: the label of the assistant that asks by itself."""
    who = {"actor_kind": "agent" if by_agent else "user", "actor_label": by_agent}
    if source.project_id != target.project_id or source.id == target.id:
        raise APIError(422, "INVALID_TARGET", "A request goes to another Workspace of the Study")
    body = {**(extra or {}), "message": message, "from_workspace_id": str(source.id)}
    preview_fn = IMPACT_PREVIEWS.get((target.kind, kind))
    preview = (
        dict(preview_fn(target, body))
        if preview_fn
        else {
            "available": False,
            "summary": "The target Workspace has no preview of the effect for this kind of "
            "request.",
        }
    )
    made = await create_object(
        db,
        target,
        object_kind=kind,
        data={**body, "preview": preview},
        status="proposed",
        **who,
        actor_user_id=actor_user_id,
        based_on=based_on,
        refs=[ref("workspace", str(source.id), None)],
        summary=f"Request ({REQUEST_NAMES[kind]}) from Workspace {source.name}: {message}",
    )
    await append_record(
        db,
        source.id,
        kind="request.sent",
        payload={"summary": f"Sent a request ({REQUEST_NAMES[kind]}) to Workspace {target.name}."},
        **who,
        actor_user_id=actor_user_id,
        refs=[ref(kind, made.object_id, 1), ref("workspace", str(target.id), None)],
    )
    return made


async def decide_request(
    db: AsyncSession, target: Workspace, object_id: str, *, approve: bool, actor_user_id: UUID
) -> StudyRecord:
    row = await creation(db, target.project_id, object_id, 1)
    if row is None or row.workspace_id != target.id or row.object_kind not in REQUEST_KINDS:
        raise APIError(404, "NOT_FOUND", "Request was not found")
    status = "approved" if approve else "rejected"
    step = await transition(
        db, target.project_id, object_id, 1, status, actor_kind="user", actor_user_id=actor_user_id
    )
    source_id = row.payload.get("data", {}).get("from_workspace_id")
    if source_id:
        await append_record(
            db,
            UUID(source_id),
            kind="request.decided",
            payload={
                "summary": f"Request ({REQUEST_NAMES[row.object_kind]}) sent to Workspace "
                f"{target.name}: {STATUS_TEXT[status]}.",
                "status": status,
            },
            actor_kind="user",
            actor_user_id=actor_user_id,
            refs=[ref(row.object_kind, object_id, 1), ref("workspace", str(target.id), None)],
        )
    return step
