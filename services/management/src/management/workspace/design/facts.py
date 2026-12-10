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

from typing import Any
from uuid import UUID

import pandas as pd
from logos_data.objects import Look
from logos_dataset.dictionary import confirmed_roles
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
from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace import objects
from management.workspace.data import service as data_service
from management.workspace.data.jobs import KNOWN, jobs_of, refusal
from management.workspace.data.lifecycle import published_from_recipe, recipe_id
from management.workspace.data.store import Actor
from management.workspace.models import Workspace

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
    if outcome in frame.columns and pd.api.types.is_numeric_dtype(frame[outcome]):
        return "continuous"
    return "categorical"


def _part(look: Look, seal) -> str:
    if seal is None or not look.seal:
        return "all"
    if look.rows_digest == seal.exploration_digest:
        return "exploration"
    if look.rows_digest == seal.confirmation_digest:
        return "sealed"
    return "all"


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
    scoped = {
        col: part["level"]
        for part in document["readiness"].get("scoped", [])
        for col in part.get("columns", [])
    }
    roles = confirmed_roles(work.record, work.version.id)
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
