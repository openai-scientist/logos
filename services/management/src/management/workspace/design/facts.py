"""What a design Workspace reads from the other Workspaces, as the facts the design core takes.

- ``data_facts``: the data stage's handoff document of a data Workspace of the same project, read
  on its data host (only counts, names and states leave it, never a row), with the seal, the
  looks at the outcome placed on their part of the rows, the roles, the forbidden columns and the
  open timing questions; ``published`` says whether a version made from its recipe is published,
  the data stage's official output.
- ``question_facts``: the question an object of another Workspace carries, or one typed in by
  hand (an external source, labelled "external source, not checked").

The sealed rows are spent (``Sealed.spent``) once any look at the outcome read them, on the
Workspace path and the published one alike (``_sealed``): the official opening after a lock
(``with_current_exposure`` adds it), or a look that read every row before the seal, whichever
columns it named. The data stage holds such a version below confirmation for the same reason (its
condition ``seal_before_looks``). ``published_revision`` is the newest revision of the data
Workspace published from its recipe: a newer one later marks the design's data as stale."""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from types import SimpleNamespace
from typing import Any, Literal
from uuid import UUID

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.cells import is_class
from logos_data.objects import Look
from logos_data.statements import (
    AFTER_GROUPS,
    AFTER_OUTCOME,
    BEFORE_GROUPS,
    SETTLED,
    Statement,
    before_outcome,
    lifted,
    timing,
)
from logos_dataset.dictionary import confirmed_roles
from logos_dataset.steps import part_converted
from logos_design import ceiling, inputs
from logos_design.model import (
    ColumnFact,
    Converted,
    DataFacts,
    DataLimit,
    HandedRule,
    LookFact,
    QuestionFacts,
    Sealed,
    Unmet,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace import objects, products
from management.workspace.data import service as data_service
from management.workspace.data.jobs import KNOWN, jobs_of, refusal
from management.workspace.data.lifecycle import (
    line_recipe,
    published_from_recipe,
    recipe_id,
    replacement,
    whole_line,
)
from management.workspace.data.tables import ParentUnreadable, exploration_rows, parent_table
from management.workspace.data_use import IN_USE, require_usable, usable, use_of
from management.workspace.design.service import UNIT_DOUBT
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import Reads, rows_opened
from management.workspace.record import Actor
from management.workspace.statements import known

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
            IN_USE,
        )
    )
    numbers = [
        int((v.source_details or {}).get("revision") or 0)
        for v in versions
        if (v.source_details or {}).get("recipe_object_id") == recipe
    ]
    return max(numbers) if numbers else None


async def handoff_row(db: AsyncSession, data: DataFacts) -> StudyRecord | None:
    """The ``data.handoff`` record of the data version a plan was written on. A plan on a handoff
    names the published version; one on a Workspace names the revision of its recipe."""
    rows = list(await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == UUID(data.workspace_id),
            StudyRecord.object_kind == "data.handoff",
            StudyRecord.kind == "object.committed",
        )
        .order_by(StudyRecord.seq.desc())
    ))  # fmt: skip
    named = {data.publication_id, data.clean_version_id}
    for row in rows:
        if row.payload["data"]["dataset_version_id"] in named:
            return row
    for row in rows:
        version = await db.get(PlatformVersion, UUID(row.payload["data"]["dataset_version_id"]))
        details = (version.source_details or {}) if version is not None else {}
        if data.published_revision and details.get("revision") == data.published_revision:
            return row
    return None


async def data_stale(db: AsyncSession, design) -> bool:
    """Whether the data Workspace published a newer revision than the one the design pinned."""
    if design.data.publication_id is not None:
        version = await db.get(PlatformVersion, UUID(design.data.publication_id))
        return use_of(version) != "in_use"
    pinned = design.data.published_revision
    if pinned is None:
        return False
    source = await db.get(Workspace, UUID(design.data_workspace_id))
    if source is None:
        return False
    newest = await published_revision(db, source)
    return newest is not None and newest > pinned


async def data_movable(db: AsyncSession, design) -> bool:
    """Whether the plan can move to the newer version at all: it must split its rows as the pinned
    one does (``newer_publication`` refuses any other), so nobody is offered a move that fails."""
    if design.data.publication_id is None:
        return True
    version = await db.get(PlatformVersion, UUID(design.data.publication_id))
    newer = await replacement(db, version) if version is not None else None
    if version is None or newer is None:
        return False
    try:
        ensure_same_split(version, newer)
    except APIError:
        return False
    return True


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


def _looks(
    looks: list[dict[str, Any]],
    seal_id: str | None,
    exploration_digest: str | None,
    confirmation_digest: str | None,
) -> list[LookFact]:
    """Each look at the outcome on the part of the rows it read. A look taken under no seal, or
    under another one, read every row; ``check`` is kept for each that reached the sealed rows."""
    parts = {exploration_digest: "exploration", confirmation_digest: "sealed"}
    out = []
    for look in looks:
        under = seal_id is not None and look.get("seal") == seal_id
        part = parts.get(look.get("rows_digest"), "all") if under else "all"
        check = None if part == "exploration" else look.get("check")
        out.append(LookFact(columns=look["columns"], part=part, check=check))  # type: ignore[arg-type]
    return out


def _seen(looks: list[LookFact]) -> bool:
    """Whether a look read the sealed rows: they confirm nothing after it, whatever it read."""
    return any(look.part != "exploration" for look in looks)


def _sealed(
    seal: dict[str, Any], rows: int, exploration_rows: int, looks: list[LookFact]
) -> Sealed | None:
    """The rows kept aside, as both reading paths hand them to the design. ``fraction`` is left
    out when the handoff does not say how the rows were split."""
    if rows < 1:
        return None
    return Sealed(
        id=seal.get("id"),
        method=seal.get("method") or "unknown",
        rows=rows,
        spent=_seen(looks),
        fraction=seal.get("fraction"),
        columns=list(seal.get("columns") or []),
        exploration_rows=exploration_rows,
    )


def _inherited(names: list[str], flagged: set[str]) -> set[str]:
    """``flagged`` with every column derived from one of them, at any remove, in the table still
    or not: the data stage names each ``{column}__{what}`` (a flag, a part of a structured text),
    and a derived column is no more known before the outcome, nor more allowed, than the column
    it was made from."""
    return flagged | {n for n in names if any(n.startswith(f"{f}__") for f in flagged if f)}


def data_state(data: DataFacts) -> dict[str, Any]:
    """What the design may know of the pinned data without seeing a sealed value: its version,
    how the rows were split and how many each part holds, whether the sealed part was opened,
    which part a dry run reads, the level the data stage reached and, below confirmation, each
    condition not met and why. A change of the unit, the population or the split is the data
    stage's: ``next`` says so."""
    sealed = data.sealed
    seal: dict[str, Any] | None = None
    if sealed is not None:
        seal = {
            "id": sealed.id,
            "method": sealed.method,
            "sealed_rows": sealed.rows,
            "exploration_rows": sealed.exploration_rows,
            "sealed_rows_are": data.sealed_state(),
        }
        if data.sealed_state() == "unseen":
            # asked "did anyone look?", a live design sent Data after an access history
            seal["rests_on"] = (
                "The platform records each look at an outcome, and none read the outcome of these "
                "rows. Counts and ranges of the other columns may cover every row: they tell "
                "nothing of the answer. This is the whole history; Data holds no other."
            )
        if sealed.method == "tail_by_order":
            seal["which_rows"] = "the last rows, in the order of the file"
        if sealed.fraction is None:
            seal["not_handed_on"] = "the fraction and the columns the rows were split by"
        else:
            seal |= {"fraction": sealed.fraction, "columns": sealed.columns}
    reads = (
        f"the exploration part ({sealed.exploration_rows or data.rows - sealed.rows} rows); "
        f"never the {sealed.rows} sealed rows; the outcome is shuffled"
        if sealed is not None
        else f"every row ({data.rows}), no row is sealed; the outcome is shuffled"
    )
    out: dict[str, Any] = {
        "data_version_id": data.data_version_id,
        "clean_version_id": data.clean_version_id,
        "rows": data.rows,
        "seal": seal,
        "dry_run_reads": reads,
        "readiness": data.readiness,
        "unmet_for_confirmation": [u.model_dump(mode="json") for u in data.unmet],
    }
    if seen := ceiling.seen(data):
        out["next"] = (
            f"{seen} The study can go on as an exploration that says so; a confirmation needs new "
            "rows, or a split over rows nobody opened. Seen rows are never called unseen."
        )
    elif sealed is not None and data.readiness != "confirmation":
        out["next"] = (
            "The confirmation the data stage sealed rows for is still open. What it still needs "
            "is in unmet_for_confirmation. A change of the unit, the population or the split is "
            "the data stage's: send the request there, and ask the researcher before the goal "
            "of a confirmation is given up."
        )
    return out


def _unmet(document: dict[str, Any]) -> list[Unmet]:
    """The conditions of the handoff's confirmation level that do not hold, with why: what a
    confirmation still needs from the data stage."""
    return [
        Unmet(name=str(c["name"]), why=str(c["why"]))
        for level in document["readiness"].get("levels", [])
        if level.get("level") == "confirmation"
        for c in level.get("conditions", [])
        if not c.get("holds")
    ]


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
    roles = confirmed_roles(work.record, work.version.id)
    names = [str(n) for n in work.frame.columns]
    forbidden = _inherited(names, forbidden)
    open_timing = _inherited(names, open_timing)
    columns = [
        ColumnFact(
            name=str(name),
            role=roles.get(str(name)),
            forbidden=str(name) in forbidden,
            measured_after_outcome=str(name) in forbidden,
            timing_open=str(name) in open_timing,
        )
        for name in work.frame.columns
    ]
    seal = work.seal
    held = seal is not None and seal.confirmation_rows > 0  # method none keeps no row aside
    looks = _looks(
        [look.model_dump() for look in work.record.items(Look)],
        seal.id if held else None,
        seal.exploration_digest if held else None,
        seal.confirmation_digest if held else None,
    )
    sealed = (
        _sealed(seal.model_dump(), seal.confirmation_rows, seal.exploration_rows, looks)
        if held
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
                rows=x.get("rows"),
            )
            for x in document.get("limitations") or []
        ],
        unmet=_unmet(document),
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
    (no clean version) is refused as not ready."""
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
            reason="INPUT_NOT_OFFICIAL",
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
        raise APIError(
            404, "NOT_FOUND", "No such question: give the id and version of one in this project"
        )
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
    return APIError(409, "INPUT_DATA_MISMATCH", message, reason="INPUT_INVALID")


async def _handed_on(db, workspace_id: UUID, version_id: UUID) -> StudyRecord | None:
    """The latest record of Data handing this version on."""
    return await db.scalar(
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


async def published_input(
    db: AsyncSession, app_state: Any, project_id: UUID, workspace_id: UUID, spec
) -> DataFacts:
    """Adapt the exact data publication to the design input. The current draft of the Data Workspace
    is never read here."""
    await data_workspace(db, project_id, workspace_id)
    try:
        version_id = UUID(spec.clean_version_id)
    except ValueError as error:
        raise _input_mismatch("Give the version_id design_inputs shows") from error
    version = await usable(db, project_id, version_id, "design")
    details = version.source_details or {}
    if (
        details.get("workspace_id") != str(workspace_id)
        or version.sha256 != spec.sha256
        or version.row_count != spec.rows
    ):
        raise _input_mismatch("Take the version, its hash and its rows from design_inputs")
    row = await _handed_on(db, workspace_id, version_id)
    if row is None:
        raise _input_mismatch("Hand this table on from its Data Workspace first")
    manifest = products.verified(row)
    if manifest is not None and manifest["result"].get("dataset_sha256") != version.sha256:
        raise _input_mismatch("The table changed: hand it on again from its Data Workspace")
    payload = row.payload["data"]
    document = payload["research_contract"]
    frozen = payload.get("facts") or document.get("facts") or {}
    if strange := {c.name for c in spec.dictionary} - set(version.column_names):
        raise _input_mismatch(f"Not columns of the table: {', '.join(sorted(strange))}")
    # what was said of a column's time since the publication, as the input holds it
    when = {c.name: c.timing for c in spec.dictionary if c.timing is not None}
    told = {c: before_outcome(t.value) for c, t in when.items() if t.status in SETTLED}
    constraints = [
        HandedRule(kind=c["kind"], columns=c.get("columns", []), value=c.get("value"))
        for c in document["constraints"]
        if not lifted(c, when)
    ]
    forbidden = {
        col for rule in constraints if rule.kind == "forbidden_column" for col in rule.columns
    }
    forbidden |= {c for c, before in told.items() if before is False}
    timing = {q["column"] for q in document.get("open_questions", [])}
    timing -= {c for c, before in told.items() if before is not None}
    forbidden = _inherited(version.column_names, forbidden)
    timing = _inherited(version.column_names, timing)
    try:
        whole, exploration = await _publication_rows(app_state, db, version, document)
    except ParentUnreadable as error:
        raise _input_mismatch(str(error)) from error
    part = details.get("seal_part") or {}
    looks = _looks(
        frozen.get("looks", []),
        part.get("seal_id"),
        part.get("source_exploration_digest"),
        part.get("source_confirmation_digest"),
    )
    # how the rows were split, when the facts frozen with the version describe the same seal
    split = frozen.get("seal") or {}
    if split.get("id") != part.get("seal_id"):
        split = {}
    seal = {**split, "id": part.get("seal_id"), "method": part.get("method")}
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
                # a yes or no written 1 and 0 is no amount
                kind="categorical"
                if name == outcome and positive is not None
                else _column_kind(exploration[name]),
                role=frozen.get("confirmed", {}).get(name),
                forbidden=name in forbidden,
                measured_after_outcome=name in forbidden,
                timing_open=name in timing,
            )
            for name in version.column_names
        ],
        constraints=constraints,
        readiness=document["readiness"]["level"],
        sealed=_sealed(seal, len(whole) - len(exploration), len(exploration), looks),
        looks=looks,
        limitations=[
            DataLimit(
                id=x["id"],
                kind=x["kind"],
                text=x["text"],
                columns=x.get("columns", []),
                rows=x.get("rows"),
            )  # fmt: skip
            for x in document.get("limitations", [])
        ],
        converted=_converted(line_recipe(await whole_line(db, version))),
        unmet=_unmet(document),
        published=True,
        published_revision=details.get("revision"),
    )


def _converted(recipe: list[dict[str, Any]]) -> list[Converted]:
    return [
        Converted(column=c, **{k: s["params"].get(k) for k in ("factor", "above", "below")})
        for s in recipe if part_converted(s) for c in s["columns"]
    ]  # fmt: skip


async def _publication_rows(app_state, db, version, document):
    """Read a verified publication and its exploration part."""
    table = await parent_table(db, app_state.file_store, version)
    if hashlib.sha256(table).hexdigest() != version.sha256:
        raise ParentUnreadable("publication_hash", "The published file changed: publish it again")
    frame = await run_in_threadpool(pd.read_parquet, io.BytesIO(table))
    return frame, await exploration_rows(app_state.file_store, version, document, frame)


async def publication_rows(app_state, db, data: DataFacts):
    """Read the same bytes and split as the design input, after rechecking current data-use
    rights."""
    source = await db.get(Workspace, UUID(data.workspace_id))
    if source is None:
        raise ParentUnreadable(
            "publication_unavailable", "Its Data Workspace is gone: choose other data"
        )
    try:
        version = await usable(
            db, source.project_id, data.publication_id, "design", data.clean_sha256
        )
    except APIError as error:
        if error.code == "DATA_USE_DENIED":
            raise
        raise ParentUnreadable("publication_unavailable", error.message) from error
    details = version.source_details or {}
    if details.get("workspace_id") != data.workspace_id:
        raise ParentUnreadable("publication_unavailable", "The pinned publication cannot be read")
    return await _publication_rows(app_state, db, version, details["research_contract"])


async def seal_opened(db: AsyncSession, project_id: UUID, seal_id: str | None) -> bool:
    """Whether the rows of this seal were seen anywhere in the project (``opened.rows_opened``)."""
    return seal_id is not None and await rows_opened(db, project_id, seal_id) is not None


async def opened_for(
    db: AsyncSession, project_id: UUID, data: DataFacts, design_id: str
) -> bool:
    """Whether the sealed rows were first opened by the Execution run of this very design: they
    were unseen when its own test read them, so its result stays a confirmation."""
    if data.sealed is None or data.sealed.id is None:
        return False
    openings = await db.scalars(
        select(StudyRecord.payload)
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.kind == "execution.seal_opened",
            StudyRecord.payload["seal_id"].as_string() == data.sealed.id,
        )
        .execution_options(include_all_runs=True)
    )
    return any(
        design_id in (p.get("designs") or []) and not p.get("opened_before") for p in openings
    )


async def with_current_exposure(
    db: AsyncSession, project_id: UUID, data: DataFacts, reads: Reads | None = None
) -> DataFacts:
    """Read downstream exploration looks and the current seal state for the pinned data."""
    if data.sealed is not None and not data.sealed.spent and _seen(data.looks):
        # pinned before the Workspace path counted a look that read every row
        data = data.model_copy(update={"sealed": data.sealed.model_copy(update={"spent": True})})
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
        .execution_options(include_all_runs=True)
    )
    looks = list(data.looks)
    for payload in seen:
        look = LookFact(columns=payload["columns"], part="exploration")
        if look not in looks:
            looks.append(look)
    if looks != data.looks:
        data = data.model_copy(update={"looks": looks})
    if data.sealed.spent and any(x.part == "sealed" and not x.columns for x in data.looks):
        return data
    # by an Explore confirmation or an Execution family, under this split or another one
    opened = await rows_opened(db, project_id, data.sealed.id, data.outcome, reads)
    if opened is None:
        return data
    return data.model_copy(
        update={
            "sealed": data.sealed.model_copy(update={"spent": True}),
            "looks": [
                *data.looks,
                LookFact(
                    columns=[], part="sealed", check=None if opened.same_split else opened.text
                ),  # fmt: skip
            ],
        }
    )


async def lock_publication(db: AsyncSession, project_id: UUID, data: DataFacts) -> None:
    """Serialize a plan decision with withdrawal, replacement and unsealing of its publication."""
    if data.publication_id is None:
        return
    await usable(db, project_id, data.publication_id, "design", data.clean_sha256, lock=True)


def ensure_same_split(before: PlatformVersion, after: PlatformVersion) -> None:
    """Whether both versions split their rows by one seal of the same source rows. The part of a
    row is followed from its source row, so no row looked at becomes a sealed one, whatever values
    were corrected and whichever rows were left out."""
    keys = ("seal_id", "source_exploration_digest", "source_confirmation_digest")
    old, new = ((v.source_details or {}).get("seal_part") or {} for v in (before, after))
    if [old.get(k) for k in keys] != [new.get(k) for k in keys]:
        raise APIError(
            409, "INPUT_DATA_STALE",
            "The new version keeps other rows sealed, so this plan cannot move to it: go on with "
            "the version it reads, or create a design on the new one.",
        )  # fmt: skip


def _moved(old: pd.Series, new: pd.Series) -> pd.Series:
    """The rows of ``new`` whose value the version before does not hold: row by row when both have
    the same number of rows, else the values left once each old one is counted off. A number is
    the same value written as text, as a column is read while a mark stands in it."""
    if pd.api.types.is_numeric_dtype(old) != pd.api.types.is_numeric_dtype(new):
        numbers = [pd.to_numeric(s, errors="coerce").astype(object) for s in (old, new)]
        old, new = (n.where(n.notna(), s) for n, s in zip(numbers, (old, new), strict=True))
    if len(old) == len(new):
        return ~((old == new) | (old.isna() & new.isna()))
    held = Counter(old.dropna().tolist())
    seen = new.groupby(new).cumcount()
    return new.notna() & (seen >= new.map(lambda value: held[value]))


async def _outcomes(app_state, db, column: str, *versions: DataFacts) -> list[pd.Series]:
    """``column`` in each version, on the rows open for exploration."""
    found = [(await publication_rows(app_state, db, d))[1][column] for d in versions]
    return [
        (s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s).reset_index(drop=True)
        for s in found
    ]


async def outcome_change(app_state, db, before: DataFacts, after: DataFacts) -> str:
    """What the correction did to the outcome of a plan, in a few sentences, counted on the rows
    kept for exploration; "" when it changed nothing there."""
    name = after.outcome
    if name is None or before.publication_id is None:
        return ""
    told = []
    if before.positive_class != after.positive_class:
        told.append(f"The value of {name} counted as the event is {after.positive_class} now; it "
                    f"was {before.positive_class}.")  # fmt: skip
    try:
        old, new = await _outcomes(app_state, db, name, before, after)
    except ParentUnreadable:
        told.append(f"The version before cannot be read any more, so what changed in {name} is not "
                    f"known: {UNIT_DOUBT}")  # fmt: skip
        return " ".join(told)
    moved = _moved(old, new)
    if moved.any() and len(old) == len(new):
        told.append(f"{int(moved.sum())} of {len(new)} values of {name} changed among the rows "
                    "open for exploration.")  # fmt: skip
    elif moved.any():
        told.append(f"The rows open for exploration are {len(new)} now, {len(old)} before, and "
                    f"{int(moved.sum())} of their values of {name} are not among the values "
                    "before.")  # fmt: skip
    if not moved.any():
        return " ".join(told)
    numbers = pd.api.types.is_numeric_dtype(old) and pd.api.types.is_numeric_dtype(new)
    if after.positive_class is not None or not numbers:
        if moved.sum() * 2 > new.notna().sum():
            told.append("Most of them did: its codes were written another way.")
    elif moved.sum() * 2 > (new.notna() & (new != 0)).sum():  # a new unit leaves a zero as it is
        told.append(f"Most of them did (the middle value was {old.median():g} and is "
                    f"{new.median():g}): {UNIT_DOUBT}")  # fmt: skip
    return " ".join(told)


async def _event(app_state, db, old: DataFacts, new: DataFacts) -> tuple[Any, Any]:
    """The kind of the plan's outcome and the class counted as its event, on the newer version:
    the class Data declares there. For one Data does not declare, the plan keeps its own while the
    new values bear it out; else the person says which value it is. With no event, the kind is the
    one its column has now."""
    if old.outcome == new.outcome and new.positive_class is not None:
        return new.outcome_kind, new.positive_class
    if old.positive_class is None:
        column = new.column(old.outcome) if old.outcome is not None else None
        return (column.kind if column and column.kind else old.outcome_kind), None
    try:
        before, after = await _outcomes(app_state, db, old.outcome, old, new)
        moved = _moved(before, after)
        if len(before) == len(after):  # a few corrected values leave the event what it was
            moved = moved[is_class(before, old.positive_class)]
            held = moved.sum() * 2 <= len(moved)
        else:
            held = not moved.any()
        held = held and is_class(after, old.positive_class).any()
    except ParentUnreadable:
        held = False
    if not held:
        raise APIError(
            409, "INPUT_INCOMPLETE",
            f"The values of {old.outcome} changed and nothing says which one is the event now "
            f"(it was {old.positive_class}). Ask the researcher, then have Data declare it, or "
            "name it in a new input. Until then the plan reads the version it has.",
        )  # fmt: skip
    return old.outcome_kind, old.positive_class


def seen_before(old: DataFacts, data: DataFacts) -> DataFacts:
    """``data`` with what goes with the plan that read ``old``: what its question was handed on
    with, and what was read. A look taken stays taken, and rows opened stay opened, whichever
    version or question the plan goes on with."""
    looks = [*data.looks, *(look for look in old.looks if look not in data.looks)]
    opened = data.sealed is not None and old.sealed is not None and old.sealed.spent
    return data.model_copy(update={
        "looks": looks,
        "limitations": [*(x for x in old.limitations if x.kind == "handoff_condition"),
                        *data.limitations],
        **({"sealed": data.sealed.model_copy(update={"spent": True})} if opened else {}),
    })  # fmt: skip


#: each moment relative to time zero, where the groups are set; before the outcome alone does
#: not say on which side of it
SINCE_START = {BEFORE_GROUPS: "before_time_zero", AFTER_GROUPS: "after_time_zero",
               AFTER_OUTCOME: "at_outcome"}  # fmt: skip


UNRECORDED = "Not recorded by Data"


def dictionary_of(
    handed: dict[str, Any], names: list[str], when: dict[str, Statement]
) -> list[dict[str, Any]]:
    """The published columns in Data's own words, each with what the project knows of its time.
    What each may be used for, and its type, the plan reads from the publication itself
    (``published_input``)."""
    contract = handed.get("research_contract") or {}
    said = {m["column"]: m for m in contract.get("dictionary") or []}
    return [
        {"name": n, "meaning": said.get(n, {}).get("meaning") or UNRECORDED,
         "unit": said.get(n, {}).get("unit"), "kind": "unknown",
         "role": "other",
         "measured": SINCE_START.get(when[n].value, "unknown") if n in when else "unknown",
         **({"timing": {k: getattr(when[n], k) for k in ("value", "status", "words", "source")}}
            if n in when else {})}
        for n in names
    ]  # fmt: skip


def as_used(fresh: list[dict[str, Any]], held: list[inputs.ColumnSpec]) -> list[dict[str, Any]]:
    """The columns ``fresh`` (``dictionary_of``) as the plan that held them used them. What its
    input says of a column's use stays, and its time where the project never spoke of it; a time
    the project gave is the project's, the meaning and the unit are Data's."""
    timed = {c["name"] for c in fresh if "timing" in c}
    used = {c.name: c.model_dump(mode="json", exclude={"timing"} | (
                {"measured"} if c.timing or c.name in timed else set()))
            for c in held}  # fmt: skip
    return [
        c | used.get(c["name"], {}) | {
            k: c[k] for k in ("meaning", "unit") if c[k] not in (None, UNRECORDED)
        }
        for c in fresh
    ]  # fmt: skip


async def newer_publication(
    app_state: Any, db: AsyncSession, project_id: UUID, design
) -> tuple[DataFacts, inputs.DesignInput | None]:
    """The facts of the version Data published in place of the one this plan reads. The plan may
    move to it while it is not locked, when the rows are split as before: a value corrected with
    the researcher's word changes no question, and what was looked at before goes with the plan,
    so a move never makes a looked-at row fresh again. With the input the plan reads from then on:
    one made from a question has its columns as Data and the project say them now."""
    old = await with_current_exposure(db, project_id, design.data)
    version = await db.get(PlatformVersion, UUID(old.publication_id))
    newer = await replacement(db, version) if version is not None else None
    if newer is None:
        require_usable(version, "design")  # withdrawn: says so, and how to go on
        raise APIError(409, "INPUT_DATA_STALE", "Data published no version in place of this one.")
    doc = inputs.DesignInput.model_validate(design.input) if design.input else None
    columns = [c for c in doc.data.dictionary if c.name in newer.column_names] if doc else []
    if design.handoff:
        handed = await _handed_on(db, UUID(old.workspace_id), newer.id)
        when = timing(await known(db, project_id))
        columns = [
            inputs.ColumnSpec.model_validate(c)
            for c in as_used(
                dictionary_of(handed.payload["data"], newer.column_names, when), columns
            )
        ] if handed else columns  # fmt: skip
    spec = SimpleNamespace(clean_version_id=str(newer.id), sha256=newer.sha256,
                           rows=newer.row_count, dictionary=columns)  # fmt: skip
    data = await published_input(db, app_state, project_id, UUID(old.workspace_id), spec)
    ensure_same_split(version, newer)
    if old.outcome is not None and data.column(old.outcome) is None:
        raise APIError(
            409, "INPUT_DATA_STALE",
            f"The new version has no column {old.outcome}, the outcome of this plan: go on with "
            "the version it reads.",
        )  # fmt: skip
    if doc:
        doc = doc.model_copy(update={"data": doc.data.model_copy(update=vars(spec))})
        data = inputs.tightened(data, doc)
    kind, event = await _event(app_state, db, old, data)
    # the outcome Data declared stays out of a plan that is on another one (``with_outcome``)
    columns = [
        c.model_copy(update={"forbidden": True})
        if c.name == data.outcome and c.name != old.outcome
        else c
        for c in data.columns
    ]
    return seen_before(old, data).model_copy(
        update={
            "columns": columns,
            "outcome": old.outcome,
            "outcome_kind": kind,
            "positive_class": event,
        }
    ), doc


def with_outcome(data: DataFacts, outcome, *, declared_binary: bool = False) -> DataFacts:
    """Bind the selected hypothesis to its actual published column and outcome type."""
    if data.publication_id is None or outcome is None:
        return data
    column = data.column(outcome.column)
    if column is None or column.kind is None:
        known = ", ".join(c.name for c in data.columns if c.kind)
        raise _input_mismatch(f"{outcome.column} has no known type: choose one of {known}")
    if data.outcome == outcome.column and data.positive_class is not None:
        if outcome.positive_class not in (None, data.positive_class):
            raise _input_mismatch(f"Give {data.positive_class} or none: Data declared it positive")
        return data
    if declared_binary and outcome.positive_class is None:
        raise APIError(
            409,
            "INPUT_INCOMPLETE",
            f"Name the positive class for the binary outcome {outcome.column}.",
            reason="INPUT_INVALID",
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
