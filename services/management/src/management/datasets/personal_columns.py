"""Which columns of a dataset hold personal data: the one owner of what is kept from the models.

The assistant's model reads the column names once, no value (``workspace.data.names``), and says
which hold personal data; a person confirms or changes that. Both are one row per column: with
``decided_at`` it is the person's and nothing but a person changes it, without one it is the
assistant's reading. A column without a row was read by nobody.

The rule: the names are read first, before any value is shown. From then on no value of a column
named personal, or of one nobody spoke of (``personal_of``), reaches a model. A column the working
recipe makes from them is hidden with them (``data.service.concealed``) and gets its own row when
the version is published: a version carries its whole answer. One named late is left out by its name
from then on, in every version; what was made from it, recorded or said before stays.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_dataset.combine import SOURCE_COLUMN
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import (
    Dataset,
    DatasetColumnClassification,
    DatasetVersion,
    DatasetVersionResource,
)
from management.datasets.personal_names import guess_personal_column
from management.datasets.service import _get_dataset, require_dataset_reader
from management.db.session import get_db
from management.projects.settings_service import effective_section

#: the one definition, told to every model that reads a column's name
HOLDS_PERSONAL_DATA = (
    "A column holds personal data when its values say who a person is: a person's name, a way to "
    "reach them (an address, a phone number, an e-mail), or an identifier of one person (a "
    "patient, client or staff number). A measurement or a fact about a person does not: age, sex, "
    "glucose, temperature, a diagnosis, a score, an income, a date of birth or of a visit; nor "
    "does a free-text note or comment, a row number, or the name or code of a place, a product "
    "or a group."
)

router = APIRouter(
    prefix="/projects/{project_id}/datasets/{dataset_id}/personal-columns", tags=["datasets"]
)

MANAGER = "project_manager"
STEWARD_ONLY = (
    "Only the member who uploaded this dataset or a Project Manager can classify its columns."
)
ERRORS = {
    403: {"model": ErrorResponse, "description": "Not a member who may read this data"},
    404: {"model": ErrorResponse, "description": "The dataset does not exist or is not yours"},
}


class PersonalColumn(BaseModel):
    column: str
    personal: bool = Field(
        description="A person's decision; before there is one, whether the column looks personal: "
        "the assistant named it, or its header or its cells read as personal."
    )
    source: Literal["unread", "detected", "confirmed"] = Field(
        description="`unread`: nobody has read the column yet. `detected`: the assistant read it "
        "from the column's name and waits for a person. `confirmed`: a person decided."
    )
    decided_by_user_id: str | None = None
    decided_at: datetime | None = None


class PersonalColumns(BaseModel):
    columns: list[PersonalColumn] = Field(
        description="The columns of every version, those of the newest first, in file order."
    )
    can_edit: bool = Field(
        description="True for the member who uploaded the dataset and for a Project Manager."
    )


class PersonalColumnChange(BaseModel):
    column: str = Field(min_length=1, max_length=255)
    personal: bool


class PersonalColumnsUpdate(BaseModel):
    columns: list[PersonalColumnChange] = Field(min_length=1, max_length=500)


@dataclass(frozen=True, slots=True)
class Personal:
    """The columns of the data a Workspace reads. ``hidden``: those that hold personal data;
    ``unread``: those nobody has spoken of; ``cleared``: those a person said hold none; ``known``:
    every column of that data, None when nothing is kept from the models."""

    unread: frozenset[str] = frozenset()
    hidden: frozenset[str] = frozenset()
    cleared: frozenset[str] = frozenset()
    known: frozenset[str] | None = None

    @property
    def withheld(self) -> frozenset[str]:
        """The columns whose values reach no model."""
        return self.hidden | self.unread

    def kept_of(self, columns: Iterable[Any]) -> frozenset[str]:
        """Of the columns of a table as it was read, those that reach no model: a name the data is
        not known to have was read by nobody either."""
        return frozenset(
            c for c in map(str, columns)
            if c in self.withheld or (self.known is not None and c not in self.known)
        )  # fmt: skip

    def may_go_again(self, read: Iterable[str] | None) -> bool:
        """Whether an earlier answer, or the output of a run, may be sent to a model again.
        ``read``: the columns of the table it was made from, None when it did not keep them. Its
        words may quote any of them."""
        return not (self.withheld if read is None else self.kept_of(read))


#: what is said when an earlier result stays out (``Personal.may_go_again``)
NOT_SENT_AGAIN = (
    "The earlier result was not sent to the model again: the table it read had columns that are "
    "now left out (the dataset's personal-columns setting says which), or rows that are now "
    "kept aside."
)


def read_with(columns: Iterable[Any], before: list[str] | None) -> list[str] | None:
    """The columns behind an answer over ``columns`` that builds on one made from ``before``."""
    return None if before is None else sorted({*map(str, columns), *before})


def shown(items: Iterable[dict[str, Any]], hidden: frozenset[str]) -> list[dict[str, Any]]:
    """Of recorded items (a finding, a step), those on no column of ``hidden``."""
    return [x for x in items if hidden.isdisjoint(x.get("columns") or [])]


async def _rows(
    db: AsyncSession, dataset_ids: Iterable[UUID]
) -> dict[tuple[UUID, str], DatasetColumnClassification]:
    found = await db.scalars(
        select(DatasetColumnClassification).where(
            DatasetColumnClassification.dataset_id.in_(set(dataset_ids))
        )
    )
    return {(row.dataset_id, row.column_name): row for row in found}


async def stored_overrides(db: AsyncSession, dataset_id: UUID) -> dict[str, bool]:
    """The columns named personal and those a person cleared, by name. That the assistant did not
    name one clears nothing (``personal_of``): its cells are still judged."""
    rows = await _rows(db, [dataset_id])
    return {n: row.personal for (_, n), row in rows.items() if row.personal or row.decided_at}


async def masks(db: AsyncSession, project_id: UUID) -> bool:
    """Whether the project keeps personal data from view."""
    data = await effective_section(db, project_id, "data")
    return bool(data.get("pii") and data.get("mask"))


async def personal_of(
    db: AsyncSession, project_id: UUID, versions: Iterable[DatasetVersion]
) -> Personal:
    """What is kept from the models of the columns of ``versions``: what is ``said_of`` them, and
    nothing when the project masks no personal data."""
    return await said_of(db, versions) if await masks(db, project_id) else Personal()


async def _profiled_personal(db: AsyncSession, table_sha256: str) -> set[str]:
    """The columns where the upload profile's scan found a personal value, if it ran. One it only
    guessed from the name is not among them: the assistant or a person reads the names."""
    from management.datasets import profiling

    row = (await profiling.current_checks(db, table_sha256)).get("privacy")
    if row is None or row.status != "done" or not row.result:
        return set()
    return {name for name, x in (row.result.get("columns") or {}).items() if x.get("matches")}


async def said_of(db: AsyncSession, versions: Iterable[DatasetVersion]) -> Personal:
    """What is said of the columns of ``versions``, read together: those named personal, those
    whose cells read as personal at upload (``personal_values``, on the version or one it comes
    from) that no person cleared, and those nobody spoke of."""
    versions = list(versions)
    rows = await _rows(db, [v.dataset_id for v in versions])
    unread: set[str] = set()
    hidden: set[str] = set()
    known = {SOURCE_COLUMN}  # added by the platform when it stacks files
    cleared = {n for (_, n), row in rows.items() if row.decided_at and not row.personal}
    for version in versions:
        found: set[str] = set()
        seen: DatasetVersion | None = version
        while seen is not None:
            found |= set(seen.personal_values or [])
            if table := seen.output_sha256 or seen.package_sha256:
                # the upload profile reads every cell of each column, not the first rows only
                found |= await _profiled_personal(db, table)
            parent = seen.parent_version_id
            seen = await db.get(DatasetVersion, parent) if parent is not None else None
        names = await columns_of(db, version)
        held = {n: rows.get((version.dataset_id, n)) for n in names}
        known |= held.keys()
        unread |= {n for n, row in held.items() if row is None}
        hidden |= {n for n, row in held.items() if row is not None and row.personal}
        hidden |= {n for n in found if not (r := rows.get((version.dataset_id, n)))
                   or r.personal or not r.decided_at}  # fmt: skip
    return Personal(
        frozenset(unread), frozenset(hidden), frozenset(cleared - hidden), frozenset(known)
    )


async def record_reading(
    db: AsyncSession, versions: Iterable[DatasetVersion], personal: Iterable[str]
) -> None:
    """The assistant's reading of the column names of ``versions``: ``personal`` are named, a
    column nobody read before and not named is not. What was named stays: only a person clears a
    column, and what a person decided is not changed here."""
    versions, named = list(versions), set(personal)
    rows = await _rows(db, [v.dataset_id for v in versions])
    for version in versions:
        for name in await columns_of(db, version):
            row = rows.get((version.dataset_id, name))
            if row is None:
                row = rows[version.dataset_id, name] = DatasetColumnClassification(
                    dataset_id=version.dataset_id, column_name=name, personal=name in named
                )
                db.add(row)
            elif row.decided_at is None and name in named:
                row.personal = True
    await db.flush()


async def decide(
    db: AsyncSession, dataset_id: UUID, decisions: dict[str, bool], user_id: UUID
) -> int:
    """A person's decision on each column of ``decisions``; how many it changed or confirmed."""
    rows = await _rows(db, [dataset_id])
    changed = 0
    for name, personal in decisions.items():
        row = rows.get((dataset_id, name))
        if row is None:
            row = DatasetColumnClassification(dataset_id=dataset_id, column_name=name)
            db.add(row)
        elif row.personal == personal and row.decided_at is not None:
            continue
        row.personal, row.decided_by_user_id = personal, user_id
        row.decided_at = datetime.now(UTC)
        changed += 1
    await db.flush()
    return changed


async def columns_of(db: AsyncSession, version: DatasetVersion) -> list[str]:
    """The columns of a version, in file order; those of every file of a package."""
    if version.layout != "package":
        return list(version.column_names or [])
    resources = await db.scalars(
        select(DatasetVersionResource)
        .where(DatasetVersionResource.version_id == version.id)
        .order_by(DatasetVersionResource.position)
    )
    return list(
        dict.fromkeys(name for resource in resources for name in resource.column_names or [])
    )


async def _all_columns(db: AsyncSession, dataset_id: UUID) -> list[str]:
    """The columns of every version of the dataset, those of the newest first."""
    versions = await db.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.created_at.desc())
    )
    return list(dict.fromkeys([c for v in versions.all() for c in await columns_of(db, v)]))


async def _looks_personal(db: AsyncSession, dataset_id: UUID) -> set[str]:
    """The columns whose cells read as personal in some version, as the preview hides them."""
    found: set[str] = set()
    versions = await db.scalars(
        select(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id)
    )
    for version in versions.all():
        found |= set(version.personal_values or [])
        if table := version.output_sha256 or version.package_sha256:
            found |= await _profiled_personal(db, table)
    return found


async def _view(db: AsyncSession, dataset: Dataset, can_edit: bool) -> PersonalColumns:
    stored = await _rows(db, [dataset.id])
    looks = await _looks_personal(db, dataset.id)
    columns = []
    for name in await _all_columns(db, dataset.id):
        row = stored.get((dataset.id, name))
        columns.append(
            PersonalColumn(
                column=name,
                personal=row.personal
                if row is not None and (row.personal or row.decided_at)
                else name in looks or guess_personal_column(name),
                source="unread" if row is None else "confirmed" if row.decided_at else "detected",
                decided_by_user_id=str(row.decided_by_user_id)
                if row and row.decided_by_user_id
                else None,
                decided_at=row.decided_at if row else None,
            )
        )
    return PersonalColumns(columns=columns, can_edit=can_edit)


def can_edit(dataset: Dataset, principal: Principal, membership) -> bool:
    is_manager = membership is not None and membership.role_code == MANAGER
    return dataset.created_by_user_id == principal.user.id or is_manager


async def answered(
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    versions: Iterable[DatasetVersion],
    listed: frozenset[str],
    unread: frozenset[str],
    personal: list[str] | None,
) -> None:
    """The person's answer on the card of the data they hand on: ``personal``, the columns the card
    ``listed`` (those a step made from them among them) as they leave it, or None to agree to it
    as it stands. What is on it is confirmed; what they took off is cleared, and so is each of the
    ``unread`` columns the card named that they did not add. A member who may not classify the
    dataset's columns agrees to nothing of it, and may not change the list."""
    versions = list(versions)
    known = {v.id: set(await columns_of(db, v)) for v in versions}
    wanted = set(listed if personal is None else personal)
    made = listed.difference(*known.values())  # by the steps: in the version handed on alone
    if unknown := sorted(wanted.difference(*known.values(), listed)):
        raise APIError(422, "UNKNOWN_COLUMN", f"The dataset has no column named {unknown[0]!r}")
    _, membership = await require_project_access(db, principal, project_id)
    for version in versions:
        dataset = await db.get(Dataset, version.dataset_id)
        if not can_edit(dataset, principal, membership):
            if wanted != listed:
                raise APIError(403, "DATASET_STEWARD_ONLY", STEWARD_ONLY)
            continue
        mine = (wanted | listed | unread) & (known[version.id] | made)
        await decide(db, dataset.id, {c: c in wanted for c in mine}, principal.user.id)


@router.get(
    "",
    response_model=ApiResponse[PersonalColumns],
    summary="Which columns of a dataset hold personal data",
    description=(
        "Every column of every version, the newest first: what a person decided, else what the "
        "assistant read from its name, else `unread`. Same access as a preview."
    ),
    responses=ERRORS,
)
async def read_personal_columns(
    project_id: UUID,
    dataset_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[PersonalColumns]:
    await require_dataset_reader(db, principal, project_id)
    _, membership = await require_project_access(db, principal, project_id)
    dataset = await _get_dataset(db, project_id, dataset_id)
    return ok(await _view(db, dataset, can_edit(dataset, principal, membership)))


@router.put(
    "",
    response_model=ApiResponse[PersonalColumns],
    summary="Confirm or change which columns hold personal data",
    description=(
        "Only the member who uploaded the dataset or a Project Manager. Each column named is "
        "stored as a decision; columns not named keep what they had. Previews and what the "
        "models are sent follow the stored decisions from then on."
    ),
    responses={
        **ERRORS,
        409: {"model": ErrorResponse, "description": "PROJECT_ARCHIVED"},
        422: {"model": ErrorResponse, "description": "UNKNOWN_COLUMN"},
    },
)
async def update_personal_columns(
    project_id: UUID,
    dataset_id: UUID,
    body: PersonalColumnsUpdate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[PersonalColumns]:
    await require_dataset_reader(db, principal, project_id)
    project, membership = await require_project_access(db, principal, project_id)
    ensure_writable_project(project)
    dataset = await _get_dataset(db, project_id, dataset_id)
    if not can_edit(dataset, principal, membership):
        raise APIError(403, "DATASET_STEWARD_ONLY", STEWARD_ONLY)
    known = set(await _all_columns(db, dataset.id))
    unknown = [change.column for change in body.columns if change.column not in known]
    if unknown:
        raise APIError(422, "UNKNOWN_COLUMN", f"The dataset has no column named {unknown[0]!r}")
    changed = await decide(
        db, dataset.id, {c.column: c.personal for c in body.columns}, principal.user.id
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="dataset.personal_columns_updated",
        resource_type="dataset",
        resource_id=dataset.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"columns": len(body.columns), "changed": changed},
    )
    return ok(await _view(db, dataset, True), "Personal data columns saved")
