"""What a design Workspace reads from the other Workspaces, as the facts the design core takes.

- ``data_facts``: the data stage's handoff document of a data Workspace of the same project, read
  on its data host (only counts, names and states leave it, never a row), with the seal, the
  looks at the outcome placed on their part of the rows, the roles, the forbidden columns and the
  open timing questions; ``published`` says whether a version made from its recipe is published,
  the data stage's official output (BR-ED-01).
- ``question_facts``: the question an object of another Workspace carries, or one typed in by
  hand (an external source, labelled "nguồn ngoài, chưa kiểm").

Whether the sealed rows were opened (``Sealed.spent``, EX-ED-07) is read from the data stage's
look record: a look on the sealed part spends it. Execution, which opens it once after a lock,
writes its own opening to the same ledger when it is built; until then only the data stage can
have opened it. ``published_revision`` is the newest revision of the data Workspace published
from its recipe: a newer one later marks the design's data as stale (EX-ED-18)."""

from __future__ import annotations

import hashlib
import io
from typing import Any, Literal
from uuid import UUID

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.objects import Look
from logos_dataset.dictionary import confirmed_roles
from logos_dataset.handoff import DECIDED
from logos_dataset.seal import NotSealed, PartGate, SealBroken
from logos_design.model import (
    ColumnFact,
    DataFacts,
    DataLimit,
    HandedRule,
    LookFact,
    QuestionFacts,
    Sealed,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.governance import ensure_publication_use
from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace import objects, products
from management.workspace.data import service as data_service
from management.workspace.data.jobs import KNOWN, jobs_of, refusal
from management.workspace.data.lifecycle import published_from_recipe, recipe_id
from management.workspace.data.tables import ParentUnreadable, parent_table
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor

COMPUTE_LOOK = "design.look"

SPENT_UNKNOWN = (
    "Whether the sealed rows were opened elsewhere is not read yet (the part ledger is not wired "
    "to the platform): treat a confirmation on them as unchecked on that point."
)


def sealed_spent(data: DataFacts) -> bool | None:
    """Whether the sealed part was opened, as the look record shows; None with no seal."""
    if data.sealed is None:
        return None
    return bool(data.sealed.spent)


async def published_revision(db: AsyncSession, workspace: Workspace) -> int | None:
    """The newest revision of this data Workspace's recipe that is published and active."""
    recipe = await recipe_id(db, workspace.id)
    if recipe is None:
        return None
    versions = await db.scalars(
        select(PlatformVersion)
        .join(Dataset, Dataset.id == PlatformVersion.dataset_id)
        .where(
            Dataset.project_id == workspace.project_id,
            PlatformVersion.kind == "published",
            PlatformVersion.status == "active",
        )
    )
    numbers = [
        int((v.source_details or {}).get("revision") or 0)
        for v in versions
        if (v.source_details or {}).get("recipe_object_id") == recipe
    ]
    return max(numbers) if numbers else None


async def data_stale(db: AsyncSession, design) -> bool:
    """Whether the data Workspace published a newer revision than the one the design pinned."""
    if design.data.publication_id is not None:
        version = await db.get(PlatformVersion, UUID(design.data.publication_id))
        return version is None or version.status != "active"
    pinned = design.data.published_revision
    if pinned is None:
        return False
    source = await db.get(Workspace, UUID(design.data_workspace_id))
    if source is None:
        return False
    newest = await published_revision(db, source)
    return newest is not None and newest > pinned


def _outcome_kind(frame: pd.DataFrame, outcome: str | None, positive: Any) -> str:
    if outcome is None:
        return "none"
    if positive is not None:
        return "binary"
    return _column_kind(frame[outcome]) if outcome in frame.columns else "categorical"


def _column_kind(series: pd.Series) -> Literal["continuous", "categorical"]:
    return (
        "continuous"
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        else "categorical"
    )


def _part(look: Look, seal) -> str:
    if seal is None or not look.seal:
        return "all"
    if look.rows_digest == seal.exploration_digest:
        return "exploration"
    if look.rows_digest == seal.confirmation_digest:
        return "sealed"
    return "all"


def _parent(name: str, names: set[str]) -> str | None:
    """The column a derived one was made from: the data stage names each ``{column}__{what}``
    (a flag, a part of a structured text), and a derived column is no more known before the
    outcome, nor more allowed, than the column it was made from."""
    head = name.rsplit("__", 1)[0] if "__" in name else None
    while head:
        if head in names:
            return head
        head = head.rsplit("__", 1)[0] if "__" in head else None
    return None


def _inherited(names: list[str], flagged: set[str]) -> set[str]:
    """``flagged`` with every column derived from one of them."""
    every = set(names)
    return flagged | {n for n in names if _parent(n, every) in flagged}


def _levels(names: list[str], scoped: dict[str, str]) -> dict[str, str]:
    """``scoped`` with every derived column held at its source column's level."""
    every = set(names)
    out = dict(scoped)
    for name in names:
        parent = _parent(name, every)
        if parent in scoped and name not in scoped:
            out[name] = scoped[parent]
    return out


def _read(record, workspace_id: str, published: bool, revision: int | None) -> dict[str, Any]:
    """On the data host: the handoff and what the design needs beside it, as plain facts."""
    work = data_service.cleaning(record)
    document = data_service.handoff(record)
    constraints = [
        HandedRule(kind=c["kind"], columns=list(c.get("columns", [])), value=c.get("value"))
        for c in document["constraints"]
    ]
    forbidden = {col for c in constraints if c.kind == "forbidden_column" for col in c.columns}
    open_timing = {q["column"] for q in document.get("open_questions", [])}
    scoped = _scoped(document)
    roles = confirmed_roles(work.record, work.version.id)
    names = [str(n) for n in work.frame.columns]
    forbidden = _inherited(names, forbidden)
    open_timing = _inherited(names, open_timing)
    scoped = _levels(names, scoped)
    columns = [
        ColumnFact(
            name=str(name),
            role=roles.get(str(name)),
            forbidden=str(name) in forbidden,
            measured_after_outcome=str(name) in forbidden,
            timing_open=str(name) in open_timing,
            level=scoped.get(str(name), "confirmation"),
        )
        for name in work.frame.columns
    ]
    seal = work.seal
    looks = [
        LookFact(columns=list(look.columns), part=_part(look, seal))  # type: ignore[arg-type]
        for look in work.record.items(Look)
    ]
    sealed = (
        Sealed(
            id=seal.id,
            method=seal.method,
            rows=seal.confirmation_rows,
            spent=any(look.part == "sealed" for look in looks),
        )
        if seal is not None and seal.confirmation_rows > 0
        else None
    )
    facts = DataFacts(
        handoff_schema_version=document["schema_version"],
        workspace_id=workspace_id,
        data_version_id=document["dataset_version"]["id"],
        clean_version_id=document["clean_version"]["id"],
        clean_sha256=document["clean_version"]["tier2_sha256"],
        rows=int(document["clean_version"]["rows"]),
        outcome=document.get("outcome"),
        outcome_kind=_outcome_kind(
            work.frame, document.get("outcome"), document.get("positive_class")
        ),  # type: ignore[arg-type]
        positive_class=document.get("positive_class"),
        columns=columns,
        constraints=constraints,
        readiness=document["readiness"]["level"],
        sealed=sealed,
        looks=looks,
        limitations=[
            DataLimit(
                id=str(x["id"]),
                kind=str(x["kind"]),
                text=str(x["text"]),
                columns=[str(c) for c in x.get("columns") or []],
            )
            for x in document.get("limitations") or []
        ],
        published=published,
        published_revision=revision,
    )
    return facts.model_dump(mode="json")


async def data_workspace(db: AsyncSession, project_id: UUID, workspace_id: UUID) -> Workspace:
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "The data Workspace was not found in this project")
    if row.kind != "data":
        raise APIError(409, "NOT_A_DATA_WORKSPACE", "Pin the handoff of a data Workspace")
    return row


async def data_facts(
    app_state: Any, db: AsyncSession, project_id: UUID, workspace_id: UUID, user_id: UUID
) -> DataFacts:
    """The facts of a data Workspace's handoff now. A Workspace whose handoff cannot be built yet
    (no clean version) is refused as not ready (EX-ED-01)."""
    source = await data_workspace(db, project_id, workspace_id)
    published = await published_from_recipe(db, source)
    revision = await published_revision(db, source)
    await db.commit()
    try:
        raw = await jobs_of(app_state).run(
            app_state,
            source.id,
            lambda record: _read(record, str(source.id), published, revision),
            Actor("user", user_id, None),
        )
    except KNOWN as error:
        refused = refusal(error)
        raise APIError(
            409,
            "DESIGN_REFUSED",
            "The data stage's handoff is not ready yet: " + str(refused.message),
            reason="EX-ED-01",
        ) from error
    return DataFacts.model_validate(raw)


EXTERNAL_FIELDS = ("question_type", "text", "looked", "max_claim", "why_matters", "rivals")


async def question_facts(
    db: AsyncSession, project_id: UUID, object_id: str, version: int
) -> QuestionFacts:
    """The question an object of another Workspace carries, as it was created, with its status
    now. Its data must hold the question's fields."""
    row = await objects.creation(db, project_id, object_id, version)
    if row is None:
        raise APIError(404, "NOT_FOUND", "The question was not found in this project")
    status = await objects.status_of(db, project_id, object_id, version) or "draft"
    data = dict((row.payload or {}).get("data") or {})
    fields = {k: data[k] for k in EXTERNAL_FIELDS if k in data}
    if "question_type" not in fields or "text" not in fields:
        raise APIError(
            422,
            "NOT_A_QUESTION",
            "This object holds no question: it needs at least a question type and a text",
        )
    return QuestionFacts(
        object_id=object_id,
        version=version,
        status=status,
        external=objects.EXTERNAL in (row.labels or []),
        **fields,
    )


def _input_mismatch(message: str) -> APIError:
    return APIError(409, "INPUT_DATA_MISMATCH", message, reason="EX-ED-31")


async def published_input(
    db: AsyncSession, app_state: Any, project_id: UUID, workspace_id: UUID, spec
) -> DataFacts:
    """Adapt the exact DSW publication to ED. The current DSW draft is never read here."""
    await data_workspace(db, project_id, workspace_id)
    try:
        version_id = UUID(spec.clean_version_id)
    except ValueError as error:
        raise _input_mismatch("Use the id of the published dataset version") from error
    version = await db.get(PlatformVersion, version_id)
    details = version.source_details or {} if version is not None else {}
    if (
        version is None
        or version.kind != "published"
        or version.status != "active"
        or details.get("workspace_id") != str(workspace_id)
        or version.sha256 != spec.sha256
        or version.row_count != spec.rows
    ):
        raise _input_mismatch("Input does not match an active publication of this data Workspace")
    await ensure_publication_use(db, project_id, version)
    row = await db.scalar(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_kind == "data.handoff",
            StudyRecord.kind == "object.committed",
            StudyRecord.payload["data"]["dataset_version_id"].as_string() == str(version_id),
        )
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )
    if row is None:
        raise _input_mismatch("The publication has no data handoff")
    manifest = products.verified(row)
    if manifest is not None and manifest["result"].get("dataset_sha256") != version.sha256:
        raise _input_mismatch("The publication hash differs from the data handoff")
    payload = row.payload["data"]
    document = payload["research_contract"]
    frozen = payload.get("facts") or document.get("facts") or {}
    if {c.name for c in spec.dictionary} - set(version.column_names):
        raise _input_mismatch("The dictionary names unpublished columns")
    constraints = [
        HandedRule(kind=c["kind"], columns=c.get("columns", []), value=c.get("value"))
        for c in document["constraints"]
    ]
    forbidden = {
        col for rule in constraints if rule.kind == "forbidden_column" for col in rule.columns
    }
    timing = {q["column"] for q in document.get("open_questions", [])}
    scoped = _scoped(document)
    forbidden = _inherited(version.column_names, forbidden)
    timing = _inherited(version.column_names, timing)
    scoped = _levels(version.column_names, scoped)
    try:
        whole, exploration = await _publication_rows(app_state, db, version, document)
    except ParentUnreadable as error:
        raise _input_mismatch(str(error)) from error
    part = details.get("seal_part") or {}
    looks = []
    for look in frozen.get("looks", []):
        on = "all"
        if look.get("seal") == part.get("seal_id"):
            if look.get("rows_digest") == part.get("source_exploration_digest"):
                on = "exploration"
            elif look.get("rows_digest") == part.get("source_confirmation_digest"):
                on = "sealed"
        looks.append(LookFact(columns=look["columns"], part=on))
    held = len(whole) - len(exploration)
    outcome = document.get("outcome")
    positive = document.get("positive_class")
    return DataFacts(
        handoff_schema_version=document["schema_version"],
        workspace_id=str(workspace_id),
        publication_id=str(version.id),
        data_version_id=document["dataset_version"]["id"],
        clean_version_id=str(version.id),
        clean_sha256=version.sha256,
        source_clean_sha256=document["clean_version"]["tier2_sha256"],
        rows=len(whole),
        outcome=outcome,
        outcome_kind=_outcome_kind(exploration, outcome, positive),
        positive_class=positive,
        columns=[
            ColumnFact(
                name=name,
                kind=_column_kind(exploration[name]),
                role=frozen.get("confirmed", {}).get(name),
                forbidden=name in forbidden,
                measured_after_outcome=name in forbidden,
                timing_open=name in timing,
                level=scoped.get(name, "confirmation"),
            )
            for name in version.column_names
        ],
        constraints=constraints,
        readiness=document["readiness"]["level"],
        sealed=Sealed(
            id=part.get("seal_id"),
            method=part.get("method", "unknown"),
            rows=held,
            spent=any(look.part != "exploration" for look in looks),
        )
        if held
        else None,
        looks=looks,
        limitations=[
            DataLimit(id=x["id"], kind=x["kind"], text=x["text"], columns=x.get("columns", []))
            for x in document.get("limitations", [])
        ],
        published=True,
        published_revision=details.get("revision"),
    )


async def _publication_rows(app_state, db, version, document):
    """Read a verified publication and its exploration part. An untraceable seal blocks reading."""
    table = await parent_table(db, app_state.file_store, version)
    if hashlib.sha256(table).hexdigest() != version.sha256:
        raise ParentUnreadable("publication_hash", "The published file does not match its hash")
    frame = await run_in_threadpool(pd.read_parquet, io.BytesIO(table))
    part = (version.source_details or {}).get("seal_part")
    if part is None and not any(c["kind"] == "sealed_part" for c in document["constraints"]):
        return frame, frame
    if part and await app_state.file_store.exists(part["storage_key"]):
        raw = b"".join([chunk async for chunk in app_state.file_store.open(part["storage_key"])])
        if hashlib.sha256(raw).hexdigest() == part["sha256"]:
            try:
                mask = await run_in_threadpool(pd.read_parquet, io.BytesIO(raw))
                explore = PartGate(frame, mask["confirmation"].to_numpy(), part).exploration()
                return frame, explore
            except (NotSealed, SealBroken, ValueError, KeyError):
                pass
    raise ParentUnreadable("publication_seal", "The published seal cannot be verified")


async def publication_rows(app_state, db, data: DataFacts):
    """Read the same bytes and split as the ED input, after rechecking current data-use rights."""
    version = await db.get(PlatformVersion, UUID(data.publication_id))
    details = version.source_details or {} if version is not None else {}
    if (
        version is None
        or version.kind != "published"
        or version.status == "withdrawn"
        or version.sha256 != data.clean_sha256
        or details.get("workspace_id") != data.workspace_id
    ):
        raise ParentUnreadable("publication_unavailable", "The pinned publication cannot be read")
    source = await db.get(Workspace, UUID(data.workspace_id))
    if source is None:
        raise ParentUnreadable("publication_unavailable", "The data Workspace is unavailable")
    await ensure_publication_use(db, source.project_id, version)
    return await _publication_rows(app_state, db, version, details["research_contract"])


async def with_current_exposure(db: AsyncSession, project_id: UUID, data: DataFacts) -> DataFacts:
    """Read downstream exploration looks and the current seal state for the pinned data."""
    if data.sealed is None or data.sealed.id is None:
        return data
    seen = await db.scalars(
        select(StudyRecord.payload)
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.kind == COMPUTE_LOOK,
            StudyRecord.payload["pin"].as_string() == data.clean_version_id,
            StudyRecord.payload["data_sha256"].as_string() == data.clean_sha256,
            StudyRecord.payload["seal_id"].as_string() == data.sealed.id,
        )
        .order_by(StudyRecord.seq)
    )
    looks = list(data.looks)
    for payload in seen:
        look = LookFact(columns=payload["columns"], part="exploration")
        if look not in looks:
            looks.append(look)
    if looks != data.looks:
        data = data.model_copy(update={"looks": looks})
    opened = await db.scalar(
        select(StudyRecord.id)
        .where(
            StudyRecord.study_id == project_id,
            # opened by an Explore confirmation or by an Execution family's confirmation
            StudyRecord.kind.in_(("explore.confirmation_opened", "execution.seal_opened")),
            StudyRecord.payload["seal_id"].as_string() == data.sealed.id,
        )
        .limit(1)
    )
    if opened is None or (
        data.sealed.spent and any(x.part == "sealed" and not x.columns for x in data.looks)
    ):
        return data
    return data.model_copy(
        update={
            "sealed": data.sealed.model_copy(update={"spent": True}),
            "looks": [*data.looks, LookFact(columns=[], part="sealed")],
        }
    )


async def lock_publication(db: AsyncSession, project_id: UUID, data: DataFacts) -> None:
    """Serialize a plan decision with withdrawal, replacement and unsealing of its publication."""
    if data.publication_id is None:
        return
    version = await db.get(
        PlatformVersion, UUID(data.publication_id), with_for_update=True, populate_existing=True
    )
    if version is None or version.status != "active" or version.sha256 != data.clean_sha256:
        raise APIError(409, "HANDOFF_STALE", "Use the current published inputs.")
    await ensure_publication_use(db, project_id, version)


def with_outcome(data: DataFacts, outcome, *, declared_binary: bool = False) -> DataFacts:
    """Bind the selected hypothesis to its actual published column and outcome type."""
    if data.publication_id is None or outcome is None:
        return data
    column = data.column(outcome.column)
    if column is None or column.kind is None:
        raise _input_mismatch("The publication does not identify the selected outcome's type")
    if data.outcome == outcome.column and data.positive_class is not None:
        if outcome.positive_class not in (None, data.positive_class):
            raise _input_mismatch("Use the positive class declared by the data publication")
        return data
    if declared_binary and outcome.positive_class is None:
        raise APIError(
            409,
            "INPUT_INCOMPLETE",
            f"Name the positive class for the binary outcome {outcome.column}.",
            reason="EX-ED-31",
        )
    return data.model_copy(
        update={
            "outcome": outcome.column,
            "outcome_kind": "binary" if outcome.positive_class is not None else column.kind,
            "positive_class": outcome.positive_class,
            "columns": [
                c.model_copy(update={"forbidden": True})
                if c.name == data.outcome and c.name != outcome.column
                else c
                for c in data.columns
            ],
        }
    )


def _scoped(document: dict[str, Any]) -> dict[str, str]:
    """The level each column a limitation scopes lower is held to. A limitation that records a
    decision taken knowingly (``DECIDED``: a finding kept as it is with its reason, how a class
    outcome is scored) lowers no column; a handoff published before the data stage read it so
    still lists one, and is read here as it is read now."""
    decided = {
        x["id"] for x in document.get("limitations", []) if x.get("kind") in DECIDED and x.get("id")
    }
    return {
        col: part["level"]
        for part in document["readiness"].get("scoped", [])
        if part.get("limitation") not in decided
        for col in part.get("columns", [])
    }
