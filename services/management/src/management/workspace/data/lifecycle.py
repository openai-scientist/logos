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
  ``output_sha256`` once computed. The revision is the only store of steps: proposed, approved,
  rejected or handed on to the fold (the data core computes each change, ``jobs`` commits it).
  Adding, removing, approving or rejecting a step commits the next version;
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
import hashlib
import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.objects import DatasetVersion as CoreVersion
from logos_data.objects import Finding, Limitation, PurposeView, Seal, Step, Stored
from logos_data.params import SUITE_VERSION
from logos_data.product import ProductDraft, sha256
from logos_data.reads import Sealing, lineage, sealing
from logos_dataset.cleaning import current, declared_outcomes
from logos_dataset.coverage import (
    columns_in_use,
    coverage,
    suite_checks,
    touches,
    unchecked,
    unknown_findings,
)
from logos_dataset.decisions import treating
from logos_dataset.findings import CODE_KINDS
from logos_dataset.layers import environment
from logos_dataset.rebuild import (
    RebuildError,
    build_from_table,
    identity_sha256,
    rebuild_table_elsewhere,
    recipe_sha256,
    table_bytes,
    table_from_bytes,
)
from logos_dataset.seal import (
    published_part,
    seal_mask,
)
from logos_dataset.steps import CODE, StepRefused, fresh
from logos_dataset.steps import as_recorded as recipe_as_recorded
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.heavy import PARQUET, run_heavy
from management.datasets.holdings import SOURCE_PREFIX
from management.datasets.models import SEALED_POSITIONS, Dataset, DatasetVersion
from management.datasets.personal_columns import record_reading, shown
from management.infra.file_store import FileStore, discard
from management.workspace import objects, runs, settled
from management.workspace.data.code import sandboxed
from management.workspace.data.store import KIND_PREFIX, facts_of
from management.workspace.data.tables import (
    RECIPE,
    ParentUnreadable,
    cache_of,
    line_table,
)
from management.workspace.data_use import IN_USE, use_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.objects import DATA_HANDOFF
from management.workspace.opened import line_root, positions, sealed_by
from management.workspace.record import CORE, Actor, append_record, parse
from management.workspace.run_scope import data_floor

logger = logging.getLogger("management.workspace.data")

PUBLISHED = "dataset.published"
STALE = "input.stale"
WITHDRAWN = "input.withdrawn"
OPENABLE = ("intake", "published")
#: The readiness level a confirmatory claim needs (``logos_dataset.handoff.readiness``).
CONFIRMATION = "confirmation"
SEAL_ADVICE = (
    "A prediction or a test needs a held-out part of the data, set aside before any look at "
    "the relation with the outcome: otherwise every result is only exploratory, since the "
    "data itself suggested what is tested. Seal before running checks that read the outcome."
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
    #: The other files of the research line, declared when it opened and kept by every
    #: revision: each ``{version_id, dataset_id, role, label, output_sha256}`` and, for a
    #: lookup, its ``key`` (``tables.line_table``). Empty for a line of one file.
    inputs: list[dict[str, Any]] = field(default_factory=list)

    def data(self) -> dict[str, Any]:
        return {
            "opened_from_version_id": str(self.opened_from_version_id),
            "purpose": self.purpose,
            "outcome": self.outcome,
            "steps": self.steps,
            "output_sha256": self.output_sha256,
            "inputs": self.inputs,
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
        inputs=list(data.get("inputs") or []),
    )


async def recipe_id(db: AsyncSession, workspace_id: UUID) -> str | None:
    """The Workspace's ``recipe`` object, made when it was opened."""
    return await db.scalar(
        select(StudyRecord.object_id)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > await data_floor(db, workspace_id),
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


async def datasets_read(db: AsyncSession, workspace: Workspace) -> list[dict[str, Any]]:
    """The version the Workspace was opened from (``primary``) with the recipe revision it stands
    at, and the files its line stacks or joins (``stack``, ``lookup``)."""
    revision = await latest_revision(db, workspace)
    if revision is None:
        return []
    found = [
        await runs.describe_version(
            db, revision.opened_from_version_id, "primary",
            revision={"number": revision.number,
                      "approved_steps": sum(1 for s in revision.steps
                                            if s.get("state") == "approved"),
                      "output_sha256": revision.output_sha256},
        )
    ]  # fmt: skip
    for spec in revision.inputs:
        found.append(
            await runs.describe_version(
                db, spec["version_id"], spec["role"],
                **({"key": spec["key"]} if spec.get("key") else {}),
            )
        )  # fmt: skip
    return [entry for entry in found if entry is not None]


async def opening(db: AsyncSession, workspace: Workspace) -> Revision | None:
    """Revision 1: the version the Workspace was opened from, with its purpose and outcome."""
    return await revision_at(db, workspace, 1)


async def commit_revision(
    db: AsyncSession,
    workspace: Workspace,
    previous: Revision | None,
    revision: Revision,
    actor: Actor,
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
        actor_kind=actor.kind,
        actor_user_id=actor.user_id,
        actor_label=actor.label,
        object_id=None if previous is None else previous.object_id,
        based_on=[objects.ref("dataset_version", str(revision.opened_from_version_id), None)],
        summary=f"Revision {1 if previous is None else previous.number + 1}: {change}.",
    )
    return _revision(row)


async def core_items(
    db: AsyncSession, workspace_id: UUID, kinds: Sequence[str] = (), before: int | None = None
) -> list[Stored]:
    """The data core's objects the Workspace holds (of ``kinds`` only, when given), in the order
    they were written; ``before``: those it held when it wrote that record."""
    held = StudyRecord.object_kind
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.seq > await data_floor(db, workspace_id),
            held.in_([f"{KIND_PREFIX}{k}" for k in kinds])
            if kinds
            else held.like(f"{KIND_PREFIX}%"),
            *([StudyRecord.seq < before] if before is not None else []),
        )
        .order_by(StudyRecord.seq.asc())
    )
    return [parse(row.payload[CORE]) for row in rows if CORE in (row.payload or {})]


class Held:
    """Objects of the core read as a record is (``items``)."""

    def __init__(self, items: list[Stored]) -> None:
        self._items = items

    def items(self, kind: type[Stored] | None = None):
        return (i for i in self._items if kind is None or type(i) is kind)


def read_from(items: list[Stored], opened_from: UUID | str) -> CoreVersion | None:
    versions = [v for v in items if isinstance(v, CoreVersion)]
    mine = [v for v in versions if v.source.partition("#")[0] == f"{SOURCE_PREFIX}{opened_from}"]
    return next(reversed(mine or versions), None)


def outcomes_of(items: list[Stored], opened_from: UUID | str, outcome: str | None) -> list[str]:
    """Every column declared an outcome of the Workspace's data version
    (``cleaning.declared_outcomes``), the outcome declared at the opening first: what every build
    of a revision's table hides, and what the API names. The data version is that of the version
    the Workspace was opened from, else the latest, as ``service.cleaning`` takes it."""
    read = read_from(items, opened_from)
    declared = declared_outcomes(Held(items), read.id) if read else []  # type: ignore[arg-type]
    return [str(o) for o in dict.fromkeys([outcome, *declared]) if o]


async def outcomes(
    db: AsyncSession, workspace_id: UUID, opened_from: UUID, outcome: str | None
) -> list[str]:
    """``outcomes_of`` the Workspace's core record as the Study Record holds it now."""
    return outcomes_of(await core_items(db, workspace_id), opened_from, outcome)


def seal_suggestion(purpose: str) -> dict[str, Any] | None:
    if purpose != "predict_or_test":
        return None
    return {"suggested": True, "reason": SEAL_ADVICE}


def warnings_for(version: DatasetVersion, replaced_by: DatasetVersion | None) -> list[dict]:
    use = use_of(version)
    if use == "withdrawn":
        return [
            {
                "code": "withdrawn",
                "message": "This version was withdrawn.",
                "reason": version.status_reason,
            }
        ]
    if use == "superseded":
        return [
            {
                "code": "superseded",
                "message": "This version has a replacement.",
                "reason": version.status_reason,
                "replaced_by": None if replaced_by is None else str(replaced_by.id),
            }
        ]
    return []


async def replacement(db: AsyncSession, version: DatasetVersion) -> DatasetVersion | None:
    """The active published version of the same line, for a superseded or withdrawn
    one."""
    if use_of(version) == "in_use":
        return None
    root = await line_root(db, version)
    for candidate in await db.scalars(
        select(DatasetVersion).where(
            DatasetVersion.dataset_id == version.dataset_id,
            DatasetVersion.kind == "published",
            IN_USE,
        )
    ):
        if await line_root(db, candidate) == root:
            return candidate
    return None


# ---- revisions ------------------------------------------------------------------------------


def recipe_of(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The approved steps, in the revision's order: a step handed on to the fold, proposed or
    rejected never enters the table."""
    return [
        {
            "kind": s["kind"],
            "step_class": s["step_class"],
            "columns": list(s["columns"]),
            "params": dict(s["params"]),
        }
        for s in steps
        if s["state"] == "approved"
    ]


async def revision_output(
    app_state,
    db: AsyncSession,
    opened_from: UUID,
    steps: list[dict[str, Any]],
    outcomes: list[str],
    inputs: list[dict[str, Any]] | None = None,
) -> str | None:
    """The ``output_sha256`` of a revision's table (the line's table, ``tables.line_table``,
    plus its steps, every outcome hidden from them: ``outcomes_of``), kept in the cache by that
    hash; None when the parent cannot be read now (it is computed on publishing)."""
    parent = await db.get(DatasetVersion, opened_from)
    try:
        table = await line_table(app_state, db, parent, inputs or [])
    except ParentUnreadable:
        return None
    with sandboxed(app_state):
        child, made = await run_heavy(
            PARQUET * len(table), build_from_table, table, recipe_of(steps), outcomes
        )
    cache_of(app_state).put(made["output_sha256"], await run_in_threadpool(table_bytes, child))
    return made["output_sha256"]


def ensure_latest(latest: Revision | None, number: int) -> Revision:
    """The revision a change starts from: it must be the latest."""
    if latest is None:
        raise APIError(
            409, "WORKSPACE_NOT_OPENED", "Open this Workspace from a dataset version first"
        )
    if latest.number != number:
        raise APIError(
            409,
            "REVISION_NOT_LATEST",
            f"Revision {number} is not the latest ({latest.number}): read it again and retry",
        )
    return latest


UNDONE = "step.undone"


# ---- the assessment: integrity errors and quality limitations -------------------------------


@dataclass
class Assessment:
    errors: list[dict[str, Any]]
    limitations: list[dict[str, Any]]
    claim_level: str
    seal: Sealing
    output_sha256: str | None
    table: bytes | None = None
    child: pd.DataFrame | None = None
    #: Every outcome the table was built without (``outcomes_of``).
    outcomes: list[str] = field(default_factory=list)
    #: Its columns of personal data (``service.concealed``); None while nobody read the names.
    personal: frozenset[str] | None = None
    #: The id of the sandbox image that rebuilt it; None with no step written as code.
    sandbox_image: str | None = None

    def label(self, dataset: Dataset, number: int, parent: DatasetVersion, steps: int) -> str:
        head = (
            f"{dataset.name} · v{number} (published) · parent: {parent.kind} "
            f"v{parent.version_number} · {steps} steps · checks {SUITE_VERSION} · "
            f"claim: {self.claim_level}"
        )
        if not self.limitations:
            return head + " · no limitations"
        return (
            head
            + f" · {len(self.limitations)} limitations: "
            + "; ".join(item["text"] for item in self.limitations)
        )


def claim_of(sealed: str, readiness: dict[str, Any] | None) -> str:
    """The claim a publication states: confirmatory only when the seal allows it (``sealed``)
    and the handoff reaches the confirmation level, whose conditions also read the order of the
    rows, the units, the phases left and the timing questions."""
    reached = (readiness or {}).get("level")
    return sealed if sealed != "confirmatory" or reached == CONFIRMATION else "exploratory"


def _integrity_of_steps(steps: list[dict[str, Any]], seal: Sealing) -> list[dict[str, Any]]:
    errors = []
    waiting = [s["id"] for s in steps if s["state"] == "proposed"]
    if waiting:
        errors.append(
            {
                "code": "unapproved_steps",
                "message": f"{len(waiting)} steps are not approved: approve or drop them.",
                "steps": waiting,
            }
        )
    # a step handed on to the fold is fitted inside each fold: only one in the table leaks
    learning = [s["id"] for s in steps if s.get("learns") and s["state"] == "approved"]
    if seal.held_out and learning:
        errors.append(
            {
                "code": "learns_from_holdout",
                "message": (
                    f"{len(learning)} steps learn from every row, the sealed held-out part "
                    "included: drop them or use fixed parameters."
                ),
                "steps": learning,
            }
        )
    return errors


def _times(n: int) -> str:
    return "once" if n == 1 else f"{n} times"


def _limitations(
    items: list[Stored],
    steps: list[dict[str, Any]],
    seal: Sealing,
    parent: DatasetVersion,
    outcome: str | None,
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    findings = current([i for i in items if isinstance(i, Finding)])
    in_use = columns_in_use(
        [i for i in items if isinstance(i, PurposeView)],
        outcome=outcome,
        seal=seal.seal,
        limitations=[i for i in items if isinstance(i, Limitation)],
        data_columns=parent.column_names or [],
        recipe=steps,
    )
    unknown = [f for f in unknown_findings(findings) if touches(f.columns, f.reads_outcome, in_use)]
    if unknown:
        found.append(
            {
                "code": "unknown_findings",
                "text": (
                    "The cause of 1 finding is still unknown"
                    if len(unknown) == 1
                    else f"The cause of {len(unknown)} findings is still unknown"
                ),
                "findings": [f.id for f in unknown],
            }
        )
    # a code among a column's values (999, "unknown") that no approved step re-encodes stays in
    # the published table, whatever its class: an analysis reads it as a value of the measure
    approved = [Step(**s) for s in steps if s.get("state") == "approved"]
    every = [i for i in items if isinstance(i, Finding)]
    coded = [
        f
        for f in findings
        if f.kind in CODE_KINDS
        and f.source != "rejected"
        and f.columns
        and treating(f, lineage(f, every), approved) is None
        and touches(f.columns, f.reads_outcome, in_use)
    ]
    if coded:
        columns = sorted({c for f in coded for c in f.columns[:1]})
        # a value classified as real information stays a limitation, but is not called a code
        real = [f for f in coded if f.status == "signal"]
        open_codes = [f for f in coded if f.status != "signal"]
        said = [
            f"{len(some)} {words} {', '.join(sorted({f.columns[0] for f in some}))}"
            for some, words in (
                (open_codes, "codes still among the values of"),
                (real, "possible codes classified as real information and kept in"),
            )
            if some
        ]
        found.append(
            {
                "code": "codes_among_values",
                "text": "; ".join(said),
                "findings": [f.id for f in coded],
                "columns": columns,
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
                "text": f"{len(gaps)} kinds of error not checked "
                f"({', '.join(e['name'] for e in gaps)})",
                "kinds": [e["kind"] for e in gaps],
            }
        )
    for learns, code, words in (
        ("data", "learns_from_data", "learn from the data"),
        ("outcome", "learns_from_outcome", "learn from the outcome"),
    ):
        learning = [s for s in steps if s.get("learns") == learns]
        if learning:
            described = ", ".join(
                f"{s['kind']}({', '.join(s['columns'])}) on the {s['learned_from']} part"
                for s in learning
            )
            found.append(
                {
                    "code": code,
                    "text": f"{len(learning)} steps {words}: {described}",
                    "steps": [s["id"] for s in learning],
                }
            )
    if not seal.held_out:
        found.append({"code": "no_holdout", "text": "no held-out part"})
    elif seal.late:
        seen = max(look.rows_read for look in seal.looks_before_seal)
        columns = sorted({c for look in seal.looks_before_seal for c in look.columns})
        found.append(
            {
                "code": "late_seal",
                "text": (
                    f"the outcome was read {_times(len(seal.looks_before_seal))} before the rows "
                    f"were kept aside: the {seen} rows read no longer count as held out"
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
                    f"the outcome was read {_times(len(seal.looks))} while exploring, with "
                    f"{comparisons} comparisons and no correction for making many: what was found "
                    "is a lead, not a result"
                ),
                "looks": len(seal.looks),
                "comparisons": comparisons,
            }
        )
    use = use_of(parent)
    if use == "withdrawn":
        found.append(
            {
                "code": "parent_withdrawn",
                "text": f"the parent was withdrawn ({parent.status_reason})",
            }
        )
    elif use == "superseded":
        found.append({"code": "parent_superseded", "text": "the parent has a replacement"})
    return found


def _rebuild_in_sandbox(table: bytes, recipe, hidden) -> dict:
    """The table built again with every step written as code run anew in the sandbox."""
    with fresh():
        try:
            return build_from_table(table, recipe, hidden)[1]
        except Exception as error:  # noqa: BLE001 - a sandbox that fails is a rebuild that fails
            raise RebuildError(f"{type(error).__name__}: {error}") from error


async def _rebuilt(table: bytes, recipe, hidden) -> tuple[dict | None, str]:
    """The table built again, or None with why when the rebuild itself failed twice: a sandbox
    or a process that did not start says nothing of the table."""
    failed = ""
    for _ in range(2):
        try:
            if any(s.get("kind") == CODE for s in recipe):
                again = await asyncio.to_thread(_rebuild_in_sandbox, table, recipe, hidden)
            else:
                again = await run_heavy(
                    PARQUET * len(table), rebuild_table_elsewhere, table, recipe, hidden
                )
            return again, ""
        except RebuildError as error:
            failed = str(error)
            logger.warning("rebuild failed: %s", failed)
    return None, failed


async def whole_line(db: AsyncSession, version: DatasetVersion | None) -> list[DatasetVersion]:
    """The versions ``version`` comes from, the first first, and itself."""
    line: list[DatasetVersion] = []
    while version is not None:
        line.insert(0, version)
        parent = version.parent_version_id
        version = await db.get(DatasetVersion, parent) if parent else None
    return line


def line_recipe(line: Sequence[DatasetVersion]) -> list[dict[str, Any]]:
    """The steps of every version of ``line``, in order."""
    return [s for v in line for s in (v.source_details or {}).get("recipe") or []]


async def as_recorded(
    app_state, db: AsyncSession, version: DatasetVersion, column: str
) -> pd.DataFrame:
    """The published table with no part of ``column`` converted to another unit, row for row."""
    line = await whole_line(db, version)
    made = [v for v in line if v.kind == "published"]
    if any((v.source_details or {}).get("inputs") for v in made[1:]):
        raise ParentUnreadable(
            "joined_since", f"other files were joined after {column} was converted"
        )
    first = await db.get(DatasetVersion, made[0].parent_version_id)
    table = await line_table(app_state, db, first, made[0].source_details.get("inputs") or [])

    def make() -> pd.DataFrame | None:
        return recipe_as_recorded(
            table_from_bytes(table),
            recipe_of(line_recipe(made)),
            version.source_details["outcomes"],
            column,
        )

    with sandboxed(app_state):
        raw = await run_in_threadpool(make)
    if raw is None or len(raw) != version.row_count:
        raise ParentUnreadable(
            "converted_since", f"a later step of the cleaning rests on the converted {column}"
        )
    return raw.reset_index(drop=True)


async def _kept_apart(
    db: AsyncSession, workspace: Workspace, revision: Revision
) -> tuple[list[Stored], list[str], Sealing]:
    """The core's objects the Workspace holds now, the outcomes they name and its seal."""
    items = await core_items(db, workspace.id)
    hidden = outcomes_of(items, revision.opened_from_version_id, revision.outcome)
    return items, hidden, sealing(items, read_from(items, revision.opened_from_version_id))


async def ensure_current(
    db: AsyncSession, workspace: Workspace, revision: Revision, assessment: Assessment
) -> None:
    """``runs.Outdated`` when another seal or outcome was made since ``assessment``: neither makes
    a new revision, and a version may not state one seal and hold the rows of another."""
    _, hidden, seal = await _kept_apart(db, workspace, revision)
    if (hidden, seal.seal) != (assessment.outcomes, assessment.seal.seal):
        raise runs.Outdated


async def assess(
    db: AsyncSession,
    app_state,
    workspace: Workspace,
    revision: Revision,
    *,
    rebuild: bool,
) -> Assessment:
    """The integrity errors and the quality limitations of publishing ``revision``. The parent is
    read again (no cache) and the revision's table computed; with ``rebuild``, also built again
    in a new process and compared with ``output_sha256`` (a recipe with a step written as code is
    built again with that step run in a new sandbox, never from the cache: a plain process has no
    sandbox). Every outcome declared in the Workspace is hidden from the steps
    (``outcomes_of``)."""
    outcome = revision.outcome
    parent = await db.get(DatasetVersion, revision.opened_from_version_id)
    items, hidden, seal = await _kept_apart(db, workspace, revision)
    steps = list(revision.steps)
    errors = _integrity_of_steps(steps, seal)
    output: str | None = revision.output_sha256
    table: bytes | None = None
    child: pd.DataFrame | None = None
    image: str | None = None
    try:
        table = await line_table(app_state, db, parent, revision.inputs, fresh=True)
    except ParentUnreadable as error:
        errors.append({"code": error.code, "message": str(error)})
    if table is not None:
        recipe = recipe_of(steps)
        try:
            with sandboxed(app_state):
                child, made = await run_heavy(
                    PARQUET * len(table), build_from_table, table, recipe, hidden
                )
        except StepRefused as error:
            errors.append({"code": "recipe_fails", "message": str(error)})
        else:
            if revision.output_sha256 is None:
                # the parent could not be read when the revision was made: computed now
                revision.output_sha256 = made["output_sha256"]
            output = revision.output_sha256
            if rebuild:
                with sandboxed(app_state) as run:
                    again, failed = await _rebuilt(table, recipe, hidden)
                image = getattr(run, "image", None)
                if again is None:
                    errors.append(
                        {
                            "code": "rebuild_failed",
                            "message": (
                                "The rebuild did not run to its end, so nothing says whether it "
                                f"gives the recorded output_sha256 ({failed}). Ask again."
                            ),
                        }
                    )
                elif again["output_sha256"] != revision.output_sha256:
                    errors.append(
                        {
                            "code": "rebuild_mismatch",
                            "message": (
                                "Rebuilding from the parent plus the recipe in a new process does "
                                "not give the recorded output_sha256."
                            ),
                            "recorded_sha256": revision.output_sha256,
                            "rebuilt_sha256": again["output_sha256"],
                        }
                    )
    limitations = _limitations(items, steps, seal, parent, outcome)
    return Assessment(
        errors, limitations, seal.claim_level, seal, output, table, child, hidden,
        sandbox_image=image,
    )  # fmt: skip


# ---- publishing, withdrawing, telling the Workspaces -----------------------------------------


async def opened_from(db: AsyncSession, version: DatasetVersion) -> dict[UUID, str]:
    """The Workspaces whose recipe was opened from ``version``, in the order they were opened,
    with that recipe: the last one where several Runs of a Workspace opened the version."""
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
    return {
        row.workspace_id: str(row.object_id)
        for row in rows
        if row.payload["data"]["opened_from_version_id"] == wanted
    }


async def tell(
    db: AsyncSession,
    version: DatasetVersion,
    kind: str,
    summary: str,
    user_id: UUID,
    **more: Any,
) -> None:
    for workspace_id in await opened_from(db, version):
        await append_record(
            db,
            workspace_id,
            kind=kind,
            payload={"summary": summary, "dataset_version_id": str(version.id), **more},
            actor_kind="user",
            actor_user_id=user_id,
        )


async def handoff_of(db: AsyncSession, workspace_id: UUID, dataset_id: UUID) -> str | None:
    """The Workspace's ``data.handoff`` object for ``dataset_id``, if it handed it on before: each
    dataset a Workspace publishes into has its own, so one never supersedes another's. A handoff
    written before it named its dataset is known by the version it hands on."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == DATA_HANDOFF)
        .order_by(StudyRecord.seq.desc())
    )
    for row in rows:
        data = (row.payload or {}).get("data") or {}
        named = data.get("dataset_id")
        if named is None and data.get("dataset_version_id"):
            version = await db.get(DatasetVersion, UUID(str(data["dataset_version_id"])))
            named = None if version is None else str(version.dataset_id)
        if named == str(dataset_id):
            return row.object_id
    return None


def _part_bytes(part) -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame({"confirmation": part}).to_parquet(buffer, index=False)
    return buffer.getvalue()


#: The rows kept aside cannot be told among the published ones: a reader must not think they can.
SEAL_NOT_FOLLOWED = {
    "code": "seal_not_followed",
    "text": "the rows kept aside cannot be told in this version, so nothing can be confirmed on it",
}


async def _sealed_part(
    store: FileStore,
    assessment: Assessment,
    recipe: list[dict[str, Any]],
    key: str,
) -> dict[str, Any] | None:
    """The part of each published row when the Workspace sealed its data, stored beside the table
    (``published.part.parquet``, one column ``confirmation``) so the table itself is unchanged
    for every reader; a reader opens it only through ``PartGate``. None without a seal, or when
    the part cannot be followed from the parent rows: a reader then cannot open the version's
    confirmation rows, and nothing is guessed."""
    seal = assessment.seal.seal
    if seal is None or assessment.table is None or assessment.child is None:
        return None
    # a step written as code keeps the row key, so its rows are followed too: it runs as in the
    # assessment, in the sandbox or from the result kept of it (``steps.run_code``)
    parent = await run_in_threadpool(table_from_bytes, assessment.table)
    try:
        found = await run_in_threadpool(
            published_part, parent, seal, recipe, list(assessment.outcomes), assessment.child
        )
    except (StepRefused, ValueError, KeyError) as error:
        logger.warning("seal part not followed: %s", type(error).__name__)
        found = None
    if found is None:
        return None
    part, facts = found
    data = await run_in_threadpool(_part_bytes, part)

    async def chunks():
        yield data

    part_key = key.removesuffix("published.parquet") + "published.part.parquet"
    stored = await store.put(part_key, chunks())
    return {
        "seal_id": seal.id,
        "method": seal.method,
        "source_exploration_digest": seal.exploration_digest,
        "source_confirmation_digest": seal.confirmation_digest,
        "storage_key": part_key,
        "sha256": stored.sha256,
        SEALED_POSITIONS: positions(await run_in_threadpool(seal_mask, parent, seal)),
        **facts,
    }


async def publish(
    db: AsyncSession,
    store: FileStore,
    workspace: Workspace,
    revision: Revision,
    assessment: Assessment,
    user_id: UUID,
    request_id: str | None,
    contract: dict[str, Any] | None = None,
    again: DatasetVersion | None = None,
) -> DatasetVersion:
    """Record a published version of ``revision`` (its assessment has no error), supersede the
    older published versions of its line and tell the Workspaces on them. ``contract``: the
    research contract (``service.research_contract``), frozen with the version and committed as
    a ``data.handoff`` object another Workspace can pin. ``again``: the version of this revision
    published before, when the researcher publishes it again: the same table keeps that
    version's seal and replaces it; a table that came out different is published beside it,
    superseding nothing, so the researcher decides which one to use."""
    parent = await db.get(DatasetVersion, revision.opened_from_version_id)
    # the row lock numbers the versions: two Workspaces may publish into one dataset at once
    dataset = await db.get(Dataset, parent.dataset_id, with_for_update=True)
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
    sealed = None
    same = again is not None and again.output_sha256 == assessment.output_sha256
    try:
        recipe = recipe_of(revision.steps)
        earlier_part = (again.source_details or {}).get("seal_part") if same else None
        if earlier_part:
            # the same rows: the part each had when it was published, not today's seal
            sealed = await _copied_part(store, earlier_part, key)
        if sealed is None and (not same or _kept_by(again, assessment.seal.seal)):
            sealed = await _sealed_part(store, assessment, recipe, key)
        if sealed is None and assessment.seal.held_out:
            assessment.limitations.append(SEAL_NOT_FOLLOWED)
        env = environment()
        if assessment.sandbox_image:  # what computed the steps written as code
            env["sandbox_image"] = assessment.sandbox_image
        version = DatasetVersion(
            id=version_id,
            dataset_id=dataset.id,
            version_number=number,
            kind="published",
            parent_version_id=parent.id,
            storage_key=key,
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
                "recipe": [s for s in revision.steps if s["state"] == "approved"],
                "outcome": revision.outcome,
                "outcomes": assessment.outcomes,
                "purpose": revision.purpose,
                "workspace_id": str(workspace.id),
                "revision": revision.number,
                "recipe_object_id": revision.object_id,
                # the other files the line's table was made of (``tables.line_table``)
                **({"inputs": revision.inputs} if revision.inputs else {}),
                **({"research_contract": contract} if contract else {}),
                # the part of each row, followed from its parent row (``published_part``)
                **({"seal_part": sealed} if sealed else {}),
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
        if again is not None:
            version.source_details = {
                **version.source_details,
                "republished_from": compared(again, version),
            }
        db.add(version)
        await db.flush()
        if assessment.personal is not None:  # the columns the steps added are read with the rest
            await record_reading(db, [version], assessment.personal)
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
        # locked before any Workspace is told, the order a withdrawal takes: neither waits for the
        # other in a circle, and one withdrawn meanwhile is no longer "active" here
        older = await db.scalars(
            select(DatasetVersion)
            .where(
                DatasetVersion.dataset_id == dataset.id,
                DatasetVersion.kind == "published",
                IN_USE,
                DatasetVersion.id != version.id,
            )
            .with_for_update()
        )
        for old in list(older):
            if await line_root(db, old) != root or (again is not None and not same):
                continue
            old.status = "superseded"
            old.status_reason = f"Replaced by v{number} ({version.id})"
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
                    f"Input is stale: {dataset.name} has published v{number}, this Workspace still "
                    f"uses v{old.version_number}. Nothing reruns by itself."
                ),
                user_id,
                by=str(version.id),
            )
        await append_record(
            db,
            workspace.id,
            kind=PUBLISHED,
            payload={
                "summary": f"Published {dataset.name} v{number} from revision {revision.number}.",
                "dataset_version_id": str(version.id),
                "revision": revision.number,
                "label": version.quality_label["text"],
            },
            actor_kind="user",
            actor_user_id=user_id,
        )
        if contract:
            # one handoff per dataset of the Workspace, a new version at each publication: a
            # Workspace that pinned an earlier one is told its input is stale
            earlier = await handoff_of(db, workspace.id, dataset.id)
            if again is not None and not same:
                # published beside the old table: a handoff of its own, so the one pinned
                # stays current and may still be approved
                earlier = None
            facts = await facts_of(db, workspace)
            facts["columns"] = version.column_names
            hidden = assessment.personal  # with the names unread, every column
            hidden = frozenset(version.column_names) if hidden is None else hidden
            approved = [s for s in revision.steps if s["state"] == "approved"]
            facts["transformations"] = [
                {"step": i, "kind": s.get("kind"), "columns": s.get("columns", []),
                 "params": {k: v for k, v in (s.get("params") or {}).items() if k != "code"}
                 if shown([s], hidden) else {}}
                for i, s in enumerate(recipe_of(revision.steps), start=1)
            ]  # fmt: skip
            # why, by whom and on what ground: for the assistants after this one (``settled``)
            facts[settled.STEPS] = [
                {
                    **done,
                    **{k: s.get(k) for k in ("approved_by", "basis")},
                    "reason": s.get("reason") if shown([s], hidden) else None,
                }
                for done, s in zip(facts["transformations"], approved, strict=True)
            ]
            # how much of each column is empty in the published table, the outcome left out
            known = {str(o) for o in assessment.outcomes}
            facts["missing"] = {
                str(c): round(float(share), 6)
                for c, share in child.isna().mean().items()
                if str(c) not in known
            }
            for key_name in ("roles", "confirmed", "known_before", "distinct"):
                facts[key_name] = {
                    column: value
                    for column, value in facts[key_name].items()
                    if column in version.column_names
                }
            if facts["seal"] is not None:
                kept = sealed["confirmation_rows"] if sealed else 0
                facts["seal"] = {
                    **facts["seal"],
                    "rows": version.row_count,
                    "confirmation_rows": kept,
                    "exploration_rows": version.row_count - kept,
                }
            payload = {
                "dataset_version_id": str(version.id),
                "dataset_id": str(dataset.id),
                "dataset": dataset.name,
                "version_number": number,
                "quality_label": version.quality_label,
                "research_contract": contract,
                "facts": facts,
            }
            product = ProductDraft(
                product_schema="logos.data-handoff/1",
                result={"outcome": "produced", "content_sha256": sha256(payload),
                        "dataset_version_id": str(version.id), "dataset_sha256": version.sha256},
                inputs=[
                    {"kind": "dataset_version", "id": str(parent.id), "sha256": parent.sha256,
                     "role": "primary"},
                    *[{"kind": "dataset_version", "id": item["version_id"],
                       "sha256": item.get("sha256"), "role": item["role"]}
                      for item in revision.inputs if item["version_id"] != str(parent.id)],
                ],
                exposure=facts.get("looks", []),
                quality={"label": version.quality_label,
                         "verification": contract.get("verification")},
                readiness=[contract["readiness"]] if contract.get("readiness") else [],
                constraints=contract.get("constraints", []),
                open_items=[{"text": item} for item in contract.get("limitations", [])],
            )  # fmt: skip
            await objects.create_object(
                db, workspace, object_kind=DATA_HANDOFF, status="committed", object_id=earlier,
                data=payload, product=product,
                actor_kind="user", actor_user_id=user_id,
                summary=f"Handed off {dataset.name} v{number}: a research contract other "
                "Workspaces pin once approved.",
            )  # fmt: skip
        await db.flush()
    except BaseException:
        await asyncio.shield(discard(store, key))
        if sealed:
            await asyncio.shield(discard(store, sealed["storage_key"]))
        raise
    return version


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
        f"Warning: {dataset.name} {version.kind} v{version.version_number} was withdrawn: {reason}",
        user_id,
        reason=reason,
    )


async def published_from_recipe(
    db: AsyncSession, workspace: Workspace, revision: int | None = None
) -> bool:
    """Whether an active published version of the project was made from this Workspace's recipe
    (``data/revisions/{n}/publish`` keeps the recipe in its source details); with ``revision``,
    from that revision of it."""
    return await published_of_revision(db, workspace, revision) is not None


async def corrected_by_the_researcher(
    db: AsyncSession, workspace: Workspace, number: int | None
) -> bool:
    """Whether ``number`` corrects a version already published from this recipe and the researcher
    approved each step it adds; one that takes a step away waits for them."""
    recipe = await recipe_id(db, workspace.id)
    if recipe is None or number is None:
        return False
    published = [
        (v.source_details or {}).get("revision")
        for v in await db.scalars(
            select(DatasetVersion)
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .where(Dataset.project_id == workspace.project_id, DatasetVersion.kind == "published")
        )
        if (v.source_details or {}).get("recipe_object_id") == recipe
    ]
    before = max((n for n in published if n is not None and n < number), default=None)
    if before is None:
        return False
    old = await revision_at(db, workspace, before)
    new = await revision_at(db, workspace, number)
    if old is None or new is None:
        return False
    was, now = (
        {s["id"]: s for s in r.steps if s["state"] == "approved"} for r in (old, new)
    )  # fmt: skip
    added = [s for i, s in now.items() if i not in was]
    return (
        bool(added)
        and not was.keys() - now.keys()
        and all(s.get("approved_by") == "researcher" for s in added)
    )


async def published_of_revision(
    db: AsyncSession, workspace: Workspace, revision: int | None
) -> DatasetVersion | None:
    """The newest active published version made from this revision of the Workspace's recipe (None:
    from any)."""
    recipe = await recipe_id(db, workspace.id)
    if recipe is None:
        return None
    versions = await db.scalars(
        select(DatasetVersion)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(
            Dataset.project_id == workspace.project_id,
            DatasetVersion.kind == "published",
            IN_USE,
        )
        .order_by(DatasetVersion.version_number.desc())
    )
    return next(
        (
            v
            for v in versions
            if (v.source_details or {}).get("recipe_object_id") == recipe
            and revision in (None, (v.source_details or {}).get("revision"))
        ),
        None,
    )


async def frozen_contract(
    db: AsyncSession, workspace_id: UUID, version: DatasetVersion
) -> dict[str, Any] | None:
    """The research contract handed on with ``version``."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_kind == DATA_HANDOFF)
        .order_by(StudyRecord.seq.desc())
    )
    for row in rows:
        data = (row.payload or {}).get("data") or {}
        if data.get("dataset_version_id") == str(version.id):
            return data.get("research_contract")
    return None


def compared(before: DatasetVersion, after: DatasetVersion) -> dict[str, Any]:
    """How a version published again differs from the one it was published from."""
    old, new = list(before.column_names or []), list(after.column_names or [])
    return {
        "version_id": str(before.id),
        "version_number": before.version_number,
        "same_table": before.output_sha256 == after.output_sha256,
        "rows": {"before": before.row_count, "after": after.row_count},
        "columns_added": [c for c in new if c not in old],
        "columns_removed": [c for c in old if c not in new],
        "output_sha256": {"before": before.output_sha256, "after": after.output_sha256},
    }


def _kept_by(version: DatasetVersion, seal: Seal | None) -> bool:
    """Whether ``seal`` is the one that keeps rows of ``version`` aside: their part can then be
    made again. A version published with no seal never gets one from a later seal."""
    return seal is not None and sealed_by(version) == seal.id


async def _copied_part(store: FileStore, part: dict[str, Any], key: str) -> dict[str, Any] | None:
    """The seal part of an earlier version, copied beside a version published again from the
    same table: its rows keep the part they had. None when its file is gone or changed."""
    try:
        data = b"".join([chunk async for chunk in store.open(part["storage_key"])])
    except FileNotFoundError:
        return None
    if hashlib.sha256(data).hexdigest() != part["sha256"]:
        return None

    async def chunks():
        yield data

    part_key = key.removesuffix("published.parquet") + "published.part.parquet"
    stored = await store.put(part_key, chunks())
    return {**part, "storage_key": part_key, "sha256": stored.sha256}
