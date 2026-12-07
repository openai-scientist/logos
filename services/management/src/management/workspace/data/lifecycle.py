"""The dataset lifecycle seen from a data Workspace: open a version, keep working revisions,
publish one after its integrity checks, withdraw a version, read the lineage.

The Platform is the only place that makes a dataset version; a Workspace writes revisions and
recipes, never a byte of data.

- **Open** a Workspace from an ``intake`` or a ``published`` version (never from a ``raw`` file),
  with a purpose (``explore``, ``predict_or_test``, ``prepare_for_others``). A ``withdrawn`` or
  ``superseded`` version opens with a warning and its reason. The opening is revision 1, with no
  step.
- **Revisions** are versions of one object of kind ``recipe`` in the Workspace's Study Record
  (``objects.create_object``): the version opened from, the purpose and outcome, the steps and
  ``output_sha256`` once computed. Adding, removing or approving a step commits the next version;
  the older one is superseded by the Study Record's own life and never changed. A revision's table
  is the parent's table plus its steps, kept only in a cache by hash.
- **Seal by purpose**: a Workspace opened here may go without a seal. Its reads of the outcome
  still leave a ``Look``; its claim stays exploratory and its label says it has no held-out part.
  A seal made after a look records what was seen before it.
- **Publish**: the parent's table is read again, the recipe applied in a new process and the
  integrity errors listed; any of them refuses the publication. Without one, a ``published``
  version is made (direct parent, recipe, ``output_sha256``, frozen table, quality label), the
  older published versions of the same line are superseded and the Workspaces on them are told
  their input is stale.
- **Withdraw** a version with a reason: its status changes, nothing else, and every Workspace on it
  is told.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.cleaning import current
from logos_data.coverage import coverage, suite_checks, unchecked
from logos_data.findings import CLEAR, SKIPPED
from logos_data.layers import environment
from logos_data.objects import Finding, Look, Seal, Stored
from logos_data.params import SUITE_VERSION
from logos_data.rebuild import (
    RebuildError,
    build_from_table,
    identity_sha256,
    rebuild_table_elsewhere,
    recipe_sha256,
    table_bytes,
    table_from_bytes,
)
from logos_data.seal import UNSEALED
from logos_data.steps import StepRefused, apply_recipe, locality, spec
from logos_data.verify import INFORMATIONAL
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.core.errors import APIError
from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import FileStore
from management.workspace import objects
from management.workspace.data.store import CORE, KIND_PREFIX, parse
from management.workspace.data.tables import (
    ParentUnreadable,
    cache_of,
    cached_parent,
    parent_table,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

logger = logging.getLogger("management.workspace.data")

RECIPE = "recipe"
PUBLISHED = "dataset.published"
STALE = "input.stale"
WITHDRAWN = "input.withdrawn"
PURPOSES = ("explore", "predict_or_test", "prepare_for_others")
OPENABLE = ("intake", "published")
LEARNS_FROM_OTHER_ROWS = "learns_from_other_rows"
CLAIMS = {"exploratory": "khám phá", "confirmatory": "khẳng định"}
SEAL_ADVICE = (
    "Dự đoán hoặc kiểm định cần một phần dữ liệu giữ riêng, quyết định trước mọi lần nhìn "
    "quan hệ với outcome: nếu không, mọi kết quả chỉ là khám phá, vì chính dữ liệu đã gợi ý "
    "điều đang được kiểm. Niêm phong trước khi chạy các kiểm tra đọc outcome."
)


# ---- the opening and the Workspace's core record -------------------------------------------


@dataclass
class Revision:
    """One version of the Workspace's ``recipe`` object, as it was committed."""

    object_id: str
    workspace_id: UUID
    number: int
    opened_from_version_id: UUID
    purpose: str
    outcome: str | None
    steps: list[dict[str, Any]]
    output_sha256: str | None

    def data(self) -> dict[str, Any]:
        return {
            "opened_from_version_id": str(self.opened_from_version_id),
            "purpose": self.purpose,
            "outcome": self.outcome,
            "steps": self.steps,
            "output_sha256": self.output_sha256,
        }


def _revision(row: StudyRecord) -> Revision:
    data = row.payload["data"]
    return Revision(
        object_id=row.object_id,
        workspace_id=row.workspace_id,
        number=row.version,
        opened_from_version_id=UUID(data["opened_from_version_id"]),
        purpose=data["purpose"],
        outcome=data.get("outcome"),
        steps=list(data["steps"]),
        output_sha256=data.get("output_sha256"),
    )


async def recipe_id(db: AsyncSession, workspace_id: UUID) -> str | None:
    """The Workspace's ``recipe`` object, made when it was opened."""
    return await db.scalar(
        select(StudyRecord.object_id)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_kind == RECIPE,
            StudyRecord.version == 1,
        )
        .limit(1)
    )


async def revision_at(db: AsyncSession, workspace: Workspace, number: int) -> Revision | None:
    object_id = await recipe_id(db, workspace.id)
    if object_id is None:
        return None
    row = await objects.creation(db, workspace.project_id, object_id, number)
    return None if row is None else _revision(row)


async def latest_revision(db: AsyncSession, workspace: Workspace) -> Revision | None:
    object_id = await recipe_id(db, workspace.id)
    if object_id is None:
        return None
    number = await objects.latest_version(db, workspace.project_id, object_id)
    return await revision_at(db, workspace, int(number))


async def opening(db: AsyncSession, workspace: Workspace) -> Revision | None:
    """Revision 1: the version the Workspace was opened from, with its purpose and outcome."""
    return await revision_at(db, workspace, 1)


async def commit_revision(
    db: AsyncSession,
    workspace: Workspace,
    previous: Revision | None,
    revision: Revision,
    user_id: UUID,
    change: str,
) -> Revision:
    """Commit ``revision`` as the next version of the recipe object (the first when
    ``previous`` is None); the version before is superseded, never changed."""
    row = await objects.create_object(
        db,
        workspace,
        object_kind=RECIPE,
        data=revision.data(),
        status="committed",
        actor_kind="user",
        actor_user_id=user_id,
        object_id=None if previous is None else previous.object_id,
        based_on=[objects.ref("dataset_version", str(revision.opened_from_version_id), None)],
        summary=f"Revision {1 if previous is None else previous.number + 1}: {change}.",
    )
    return _revision(row)


async def core_items(db: AsyncSession, workspace_id: UUID) -> list[Stored]:
    """The data core's objects the Workspace holds, in the order they were written."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_kind.like(f"{KIND_PREFIX}%"),
        )
        .order_by(StudyRecord.seq.asc())
    )
    return [parse(row.payload[CORE]) for row in rows if CORE in (row.payload or {})]


@dataclass
class Sealing:
    """What the Workspace's record says about its seal and its looks at the outcome."""

    seal: Seal | None
    looks: list[Look]
    looks_before_seal: list[Look]

    @property
    def held_out(self) -> bool:
        return self.seal is not None and self.seal.method != "none"

    @property
    def late(self) -> bool:
        return self.held_out and bool(self.looks_before_seal)

    @property
    def claim_level(self) -> str:
        return "confirmatory" if self.held_out and not self.late else "exploratory"


def sealing(items: list[Stored]) -> Sealing:
    seals = [i for i in items if isinstance(i, Seal)]
    looks = [i for i in items if isinstance(i, Look)]
    seal = seals[0] if seals else None
    before: list[Look] = []
    if seal is not None:
        position = items.index(seal)
        before = [i for i in items[:position] if isinstance(i, Look) and i.seal == UNSEALED]
    return Sealing(seal, looks, before)


def seal_suggestion(purpose: str) -> dict[str, Any] | None:
    if purpose != "predict_or_test":
        return None
    return {"suggested": True, "reason": SEAL_ADVICE}


def warnings_for(version: DatasetVersion, replaced_by: DatasetVersion | None) -> list[dict]:
    if version.status == "withdrawn":
        return [
            {
                "code": "withdrawn",
                "message": "Phiên bản này đã bị thu hồi.",
                "reason": version.status_reason,
            }
        ]
    if version.status == "superseded":
        return [
            {
                "code": "superseded",
                "message": "Phiên bản này đã có bản thay thế.",
                "reason": version.status_reason,
                "replaced_by": None if replaced_by is None else str(replaced_by.id),
            }
        ]
    return []


async def replacement(db: AsyncSession, version: DatasetVersion) -> DatasetVersion | None:
    """The active published version of the same line, for a superseded one."""
    if version.status != "superseded":
        return None
    root = await line_root(db, version)
    for candidate in await db.scalars(
        select(DatasetVersion).where(
            DatasetVersion.dataset_id == version.dataset_id,
            DatasetVersion.kind == "published",
            DatasetVersion.status == "active",
        )
    ):
        if await line_root(db, candidate) == root:
            return candidate
    return None


async def line_root(db: AsyncSession, version: DatasetVersion) -> UUID:
    """The raw file a version comes from: each raw file is one line of the lineage."""
    current_version = version
    while current_version.parent_version_id is not None:
        parent = await db.get(DatasetVersion, current_version.parent_version_id)
        if parent is None:
            break
        current_version = parent
    return current_version.id


# ---- revisions ------------------------------------------------------------------------------


def recipe_of(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "kind": s["kind"],
            "step_class": s["step_class"],
            "columns": list(s["columns"]),
            "params": dict(s["params"]),
        }
        for s in steps
    ]


async def revision_output(
    app_state,
    db: AsyncSession,
    opened_from: UUID,
    steps: list[dict[str, Any]],
    outcome: str | None,
) -> str | None:
    """The ``output_sha256`` of a revision's table (the parent's plus its steps), kept in the
    cache by that hash; None when the parent cannot be read now (it is computed on publishing)."""
    parent = await db.get(DatasetVersion, opened_from)
    try:
        table = await cached_parent(app_state, db, parent)
    except ParentUnreadable:
        return None
    child, made = await run_in_threadpool(build_from_table, table, recipe_of(steps), outcome)
    cache_of(app_state).put(made["output_sha256"], table_bytes(child))
    return made["output_sha256"]


def _refused(error: StepRefused) -> APIError:
    return APIError(422, "STEP_REFUSED", str(error), reason=error.reason)


async def step_added(
    app_state,
    db: AsyncSession,
    previous: Revision,
    outcome: str | None,
    asked: dict[str, Any],
    user_id: UUID,
) -> list[dict[str, Any]]:
    """The steps of the next revision: those of ``previous`` and the step asked for, checked
    against the catalogue and the outcome rule on the table it applies to."""
    parent = await db.get(DatasetVersion, previous.opened_from_version_id)
    try:
        before = apply_recipe(
            table_from_bytes(await cached_parent(app_state, db, parent)),
            recipe_of(previous.steps),
            outcome,
        )
        step_class, params = spec(
            asked["kind"],
            asked["columns"],
            asked["params"],
            [str(c) for c in before.columns],
            outcome,
            asked["derived_from"],
        )
        entry = {"kind": asked["kind"], "step_class": step_class, "columns": asked["columns"]}
        apply_recipe(before, [{**entry, "params": params}], outcome)
    except StepRefused as error:
        raise _refused(error) from error
    except ParentUnreadable as error:
        raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
    step = {
        "id": uuid4().hex[:12],
        **entry,
        "params": params,
        "derived_from": list(asked["derived_from"]),
        "reason": asked["reason"],
        "proposed_by": str(user_id),
        "state": "proposed",
        "reviewer": None,
        "review_reason": None,
        "learns": None,
        "learned_from": None,
        "locality": {},
    }
    return [*previous.steps, step]


def _position(steps: list[dict[str, Any]], step_id: str) -> int:
    for i, s in enumerate(steps):
        if s["id"] == step_id:
            return i
    raise APIError(404, "NOT_FOUND", "Step was not found in this revision")


async def step_approved(
    app_state,
    db: AsyncSession,
    previous: Revision,
    outcome: str | None,
    step_id: str,
    reason: str | None,
    user_id: UUID,
) -> list[dict[str, Any]]:
    """The steps of the next revision with ``step_id`` approved. The row-locality test is a
    signal: a step that learns from other rows is approved and labelled as learning from the data
    (or from the outcome, for a step on the outcome) with the part it learnt from."""
    steps = [dict(s) for s in previous.steps]
    i = _position(steps, step_id)
    step = steps[i]
    if step["state"] != "proposed":
        raise APIError(409, "STEP_NOT_PROPOSED", f"This step is {step['state']}, not proposed")
    parent = await db.get(DatasetVersion, previous.opened_from_version_id)
    try:
        before = apply_recipe(
            table_from_bytes(await cached_parent(app_state, db, parent)),
            recipe_of(steps[:i]),
            outcome,
        )
        local = locality(recipe_of([step])[0], before, outcome, seed=0)
    except StepRefused as error:
        raise _refused(error) from error
    except ParentUnreadable as error:
        raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
    learns = None
    if local["local"] is False and local.get("reason") == LEARNS_FROM_OTHER_ROWS:
        learns = "outcome" if step["step_class"] == "outcome" else "data"
    steps[i] = {
        **step,
        "state": "approved",
        "reviewer": str(user_id),
        "review_reason": reason,
        "locality": local,
        "learns": learns,
        "learned_from": "all" if learns else None,
    }
    return steps


def step_removed(previous: Revision, step_id: str) -> list[dict[str, Any]]:
    steps = list(previous.steps)
    del steps[_position(steps, step_id)]
    return steps


def step_undone(previous: Revision, step_id: str) -> tuple[list[dict[str, Any]], list[str]]:
    """The steps of the next revision without ``step_id`` and the later steps that depend on it,
    and the ids of the steps taken out (the undone one first). A later step depends on a step
    taken out when it works on, or derives from, a column that step changed."""
    steps = list(previous.steps)
    i = _position(steps, step_id)
    removed, touched = [steps[i]["id"]], set(steps[i].get("columns") or [])
    for step in steps[i + 1 :]:
        uses = set(step.get("columns") or []) | set(step.get("derived_from") or [])
        if uses & touched:
            removed.append(step["id"])
            touched |= set(step.get("columns") or [])
    return [s for s in steps if s["id"] not in removed], removed


UNDONE = "step.undone"


# ---- the assessment: integrity errors and quality limitations -------------------------------


@dataclass
class Assessment:
    errors: list[dict[str, Any]]
    limitations: list[dict[str, Any]]
    claim_level: str
    output_sha256: str | None
    table: bytes | None = None
    child: pd.DataFrame | None = None

    def label(self, dataset: Dataset, number: int, parent: DatasetVersion, steps: int) -> str:
        head = (
            f"{dataset.name} · v{number} (đã công bố) · cha: {parent.kind} "
            f"v{parent.version_number} · {steps} bước · theo bộ kiểm tra {SUITE_VERSION} · "
            f"mức khẳng định: {CLAIMS[self.claim_level]}"
        )
        if not self.limitations:
            return head + " · không có giới hạn"
        return (
            head
            + f" · {len(self.limitations)} giới hạn: "
            + "; ".join(item["text"] for item in self.limitations)
        )


def _integrity_of_steps(steps: list[dict[str, Any]], seal: Sealing) -> list[dict[str, Any]]:
    errors = []
    waiting = [s["id"] for s in steps if s["state"] != "approved"]
    if waiting:
        errors.append(
            {
                "code": "unapproved_steps",
                "message": f"{len(waiting)} bước chưa được duyệt: duyệt hoặc bỏ chúng.",
                "steps": waiting,
            }
        )
    learning = [s["id"] for s in steps if s.get("learns")]
    if seal.held_out and learning:
        errors.append(
            {
                "code": "learns_from_holdout",
                "message": (
                    f"{len(learning)} bước học từ mọi dòng, kể cả phần giữ riêng đã niêm phong: "
                    "bỏ bước đó hoặc dùng tham số cố định."
                ),
                "steps": learning,
            }
        )
    return errors


def _looks_missing(items: list[Stored]) -> list[str]:
    """The checks that read the outcome with no ``Look`` on record."""
    looked = {i.check for i in items if isinstance(i, Look)}
    read = {
        i.check for i in items if isinstance(i, Finding) and i.reads_outcome and i.kind != SKIPPED
    }
    return sorted(read - looked)


def _limitations(
    items: list[Stored],
    steps: list[dict[str, Any]],
    seal: Sealing,
    parent: DatasetVersion,
    outcome: str | None,
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    findings = current([i for i in items if isinstance(i, Finding)])
    unknown = [
        f
        for f in findings
        if f.status == "unknown"
        and f.source != "rejected"
        and f.kind not in (CLEAR, SKIPPED, *INFORMATIONAL)
    ]
    if unknown:
        found.append(
            {
                "code": "unknown_findings",
                "text": f"{len(unknown)} Finding chưa biết",
                "findings": [f.id for f in unknown],
            }
        )
    ran = suite_checks() if any(f.source == "library" for f in findings) else set()
    card = coverage(
        findings, target=str(parent.id), suite_version=SUITE_VERSION, ran=ran, outcome=outcome
    )
    gaps = unchecked(card)
    if gaps:
        found.append(
            {
                "code": "unchecked_errors",
                "text": f"{len(gaps)} loại lỗi chưa kiểm ({', '.join(e['name'] for e in gaps)})",
                "kinds": [e["kind"] for e in gaps],
            }
        )
    for learns, code, words in (
        ("data", "learns_from_data", "học từ dữ liệu"),
        ("outcome", "learns_from_outcome", "học từ outcome"),
    ):
        learning = [s for s in steps if s.get("learns") == learns]
        if learning:
            described = ", ".join(
                f"{s['kind']}({', '.join(s['columns'])}) trên phần {s['learned_from']}"
                for s in learning
            )
            found.append(
                {
                    "code": code,
                    "text": f"{len(learning)} bước {words}: {described}",
                    "steps": [s["id"] for s in learning],
                }
            )
    if not seal.held_out:
        found.append({"code": "no_holdout", "text": "không có phần giữ riêng"})
    elif seal.late:
        seen = max(look.rows_read for look in seal.looks_before_seal)
        columns = sorted({c for look in seal.looks_before_seal for c in look.columns})
        found.append(
            {
                "code": "late_seal",
                "text": (
                    f"niêm phong muộn: {len(seal.looks_before_seal)} lần nhìn outcome trước khi "
                    f"niêm phong đã thấy {seen} dòng, phần đó không còn được tính là giữ riêng"
                ),
                "looks_before_seal": len(seal.looks_before_seal),
                "rows_seen": seen,
                "columns": columns,
            }
        )
    if seal.looks:
        comparisons = sum(look.comparisons for look in seal.looks)
        found.append(
            {
                "code": "uncalibrated_exploration",
                "text": (
                    f"khám phá chưa hiệu chỉnh: {len(seal.looks)} lần nhìn outcome, "
                    f"{comparisons} phép so sánh chưa hiệu chỉnh đa so sánh"
                ),
                "looks": len(seal.looks),
                "comparisons": comparisons,
            }
        )
    if parent.status == "withdrawn":
        found.append(
            {
                "code": "parent_withdrawn",
                "text": f"cha đã bị thu hồi ({parent.status_reason})",
            }
        )
    elif parent.status == "superseded":
        found.append({"code": "parent_superseded", "text": "cha đã có bản thay thế"})
    return found


async def assess(
    db: AsyncSession,
    store: FileStore,
    workspace: Workspace,
    revision: Revision,
    *,
    rebuild: bool,
) -> Assessment:
    """The integrity errors and the quality limitations of publishing ``revision``. The parent is
    read again (no cache) and the revision's table computed; with ``rebuild``, also built again
    in a new process and compared with ``output_sha256``."""
    outcome = revision.outcome
    parent = await db.get(DatasetVersion, revision.opened_from_version_id)
    items = await core_items(db, workspace.id)
    seal = sealing(items)
    steps = list(revision.steps)
    errors = _integrity_of_steps(steps, seal)
    missing = _looks_missing(items)
    if missing:
        errors.append(
            {
                "code": "outcome_read_without_look",
                "message": ("Có lần đọc outcome không ghi Look: " + ", ".join(missing) + "."),
                "checks": missing,
            }
        )
    output: str | None = revision.output_sha256
    table: bytes | None = None
    child: pd.DataFrame | None = None
    try:
        table = await parent_table(db, store, parent)
    except ParentUnreadable as error:
        errors.append({"code": error.code, "message": str(error)})
    if table is not None:
        recipe = recipe_of(steps)
        try:
            child, made = await run_in_threadpool(build_from_table, table, recipe, outcome)
        except StepRefused as error:
            errors.append({"code": "recipe_fails", "message": str(error)})
        else:
            if revision.output_sha256 is None:
                # the parent could not be read when the revision was made: computed now
                revision.output_sha256 = made["output_sha256"]
            output = revision.output_sha256
            if rebuild:
                try:
                    again = await asyncio.to_thread(rebuild_table_elsewhere, table, recipe, outcome)
                except RebuildError as error:
                    again = {"output_sha256": None, "error": str(error)}
                if again["output_sha256"] != revision.output_sha256:
                    errors.append(
                        {
                            "code": "rebuild_mismatch",
                            "message": (
                                "Dựng lại từ cha cộng công thức trong tiến trình mới không ra "
                                "output_sha256 đã ghi."
                            ),
                            "recorded_sha256": revision.output_sha256,
                            "rebuilt_sha256": again["output_sha256"],
                        }
                    )
    limitations = _limitations(items, steps, seal, parent, outcome)
    return Assessment(errors, limitations, seal.claim_level, output, table, child)


# ---- publishing, withdrawing, telling the Workspaces -----------------------------------------


async def pinned_workspaces(db: AsyncSession, version: DatasetVersion) -> list[UUID]:
    """The Workspaces whose recipe was opened from ``version``, in the order they were opened."""
    dataset = await db.get(Dataset, version.dataset_id)
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == dataset.project_id,
            StudyRecord.object_kind == RECIPE,
            StudyRecord.version == 1,
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.created_at, StudyRecord.seq)
    )
    wanted = str(version.id)
    return [
        row.workspace_id for row in rows if row.payload["data"]["opened_from_version_id"] == wanted
    ]


async def tell(
    db: AsyncSession,
    version: DatasetVersion,
    kind: str,
    summary: str,
    user_id: UUID,
    **more: Any,
) -> None:
    for workspace_id in await pinned_workspaces(db, version):
        await append_record(
            db,
            workspace_id,
            kind=kind,
            payload={"summary": summary, "dataset_version_id": str(version.id), **more},
            actor_kind="user",
            actor_user_id=user_id,
        )


async def publish(
    db: AsyncSession,
    store: FileStore,
    workspace: Workspace,
    revision: Revision,
    assessment: Assessment,
    user_id: UUID,
    request_id: str | None,
) -> DatasetVersion:
    """Record a published version of ``revision`` (its assessment has no error), supersede the
    older published versions of its line and tell the Workspaces on them."""
    parent = await db.get(DatasetVersion, revision.opened_from_version_id)
    dataset = await db.get(Dataset, parent.dataset_id)
    child = assessment.child
    newest = await db.scalar(
        select(func.max(DatasetVersion.version_number)).where(
            DatasetVersion.dataset_id == dataset.id, DatasetVersion.kind == "published"
        )
    )
    number = int(newest or 0) + 1
    version_id = uuid4()
    key = f"projects/{dataset.project_id}/datasets/{dataset.id}/{version_id}/published.parquet"
    buffer = await run_in_threadpool(table_bytes, child)

    async def chunks():
        yield buffer

    stored = await store.put(key, chunks())
    recipe = recipe_of(revision.steps)
    env = environment()
    try:
        version = DatasetVersion(
            id=version_id,
            dataset_id=dataset.id,
            version_number=number,
            kind="published",
            parent_version_id=parent.id,
            storage="platform",
            storage_key=key,
            disclosure="standard",
            original_filename=f"{dataset.name[:200]} v{number}.parquet",
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
            row_count=len(child),
            column_names=[str(c) for c in child.columns],
            source_type=parent.source_type,
            source_details={
                "identity_sha256": identity_sha256(
                    parent.output_sha256 or "", recipe_sha256(recipe), SUITE_VERSION, env
                ),
                "environment": env,
                "recipe": revision.steps,
                "outcome": revision.outcome,
                "purpose": revision.purpose,
                "workspace_id": str(workspace.id),
                "revision": revision.number,
                "recipe_object_id": revision.object_id,
            },
            recipe_sha256=recipe_sha256(recipe),
            output_sha256=assessment.output_sha256,
            checks_version=SUITE_VERSION,
            quality_label={
                "text": assessment.label(dataset, number, parent, len(recipe)),
                "limitations": assessment.limitations,
                "claim_level": assessment.claim_level,
            },
            status="active",
            created_by_user_id=user_id,
        )
        db.add(version)
        await db.flush()
        record_audit(
            db,
            actor_user_id=user_id,
            action="dataset.version_published",
            resource_type="dataset_version",
            resource_id=version.id,
            project_id=dataset.project_id,
            request_id=request_id,
            details={
                "dataset_id": str(dataset.id),
                "version_number": number,
                "parent_version_id": str(parent.id),
                "workspace_id": str(workspace.id),
                "revision": revision.number,
                "output_sha256": assessment.output_sha256,
            },
        )
        root = await line_root(db, version)
        older = await db.scalars(
            select(DatasetVersion).where(
                DatasetVersion.dataset_id == dataset.id,
                DatasetVersion.kind == "published",
                DatasetVersion.status == "active",
                DatasetVersion.id != version.id,
            )
        )
        for old in list(older):
            if await line_root(db, old) != root:
                continue
            old.status = "superseded"
            old.status_reason = f"Thay bằng v{number} ({version.id})"
            record_audit(
                db,
                actor_user_id=user_id,
                action="dataset.version_superseded",
                resource_type="dataset_version",
                resource_id=old.id,
                project_id=dataset.project_id,
                request_id=request_id,
                details={"dataset_id": str(dataset.id), "by": str(version.id)},
            )
            await tell(
                db,
                old,
                STALE,
                (
                    f"Đầu vào đã cũ: {dataset.name} có bản công bố v{number}, Workspace này vẫn "
                    f"dùng v{old.version_number}. Không có gì tự chạy lại."
                ),
                user_id,
                by=str(version.id),
            )
        await append_record(
            db,
            workspace.id,
            kind=PUBLISHED,
            payload={
                "summary": f"Công bố {dataset.name} v{number} từ revision {revision.number}.",
                "dataset_version_id": str(version.id),
                "revision": revision.number,
                "label": version.quality_label["text"],
            },
            actor_kind="user",
            actor_user_id=user_id,
        )
        await db.flush()
    except BaseException:
        await asyncio.shield(_discard(store, key))
        raise
    return version


async def _discard(store: FileStore, key: str) -> None:
    try:
        await store.delete(key)
    except Exception:
        logger.exception("could not remove the unused file %s", key)


async def withdraw(
    db: AsyncSession, version: DatasetVersion, reason: str, user_id: UUID, request_id: str | None
) -> None:
    dataset = await db.get(Dataset, version.dataset_id)
    version.status = "withdrawn"
    version.status_reason = reason
    record_audit(
        db,
        actor_user_id=user_id,
        action="dataset.version_withdrawn",
        resource_type="dataset_version",
        resource_id=version.id,
        project_id=dataset.project_id,
        request_id=request_id,
        details={"dataset_id": str(dataset.id), "kind": version.kind, "reason": reason},
    )
    await tell(
        db,
        version,
        WITHDRAWN,
        f"Cảnh báo: {dataset.name} {version.kind} v{version.version_number} "
        f"đã bị thu hồi: {reason}",
        user_id,
        reason=reason,
    )
