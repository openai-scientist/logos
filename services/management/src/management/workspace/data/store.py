"""The data core's study record kept in the platform's Study Record.

The core is a library with a synchronous record port. Before an operation, the objects a data
Workspace holds are read from the Study Record into a ``WorkspaceRecord`` (with the raw bytes of
its data versions from the file store); the core runs on it in a thread; then every object it
appended becomes a record of the Workspace, in order, chained into the audit log. So the Study
Record is the only record: nothing of the core is kept anywhere else.

Each core object is a Workspace object of kind ``data.<type>`` at version 1, whose id is the
core's content id with the Workspace's mark (two Workspaces of a Study may hold the same
content). A feature keeps one object for its life: proposed, then approved or rejected by a
transition of that object, each carrying the core's new state; steps are not core objects, the
Working Revision (the ``recipe`` object) keeps them. A new claim of a feature or a pattern
("corrected") is a new version of its object, the version before it superseded.
``based_on`` holds the refs of the objects the core says it is based on. The core line is kept
in ``payload.core`` and the object in ``payload.data``; neither holds a row of data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar
from uuid import UUID

from logos_data.facts import facts as data_facts
from logos_data.objects import DatasetVersion as CoreVersion
from logos_data.objects import (
    Feature,
    Multiverse,
    NumberWarning,
    Pattern,
    PhaseEntered,
    PhaseSummary,
    Seal,
    Stored,
)
from logos_data.params import SETTABLE
from logos_data.record import MemoryRecord
from logos_dataset.explore import claim_words
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.holdings import SOURCE_PREFIX
from management.datasets.models import DatasetVersion as PlatformVersion
from management.datasets.models import DatasetVersionResource
from management.datasets.personal_columns import Personal, shown
from management.workspace import objects
from management.workspace.data.tables import ParentUnreadable, workspace_table
from management.workspace.exposure import personal_now
from management.workspace.models import StudyRecord, Workspace
from management.workspace.objects import OFFICIAL
from management.workspace.opened import splits_beside
from management.workspace.record import (
    CORE,
    PHASE_ENTERED,
    PHASE_SUMMARY,
    SEAL_DECIDED,
    Actor,
    append_record,
    core_events,
    core_lines,
    object_id,
    replay,
)
from management.workspace.run_scope import data_floor, requested_run
from management.workspace.statements import known

KIND_PREFIX = "data."
Computed = TypeVar("T")


def data_id(core: str, workspace_id: UUID, floor: int = 0) -> str:
    """Keep legacy IDs at floor zero and distinguish identical objects in fresh runs."""
    marked = object_id(core, workspace_id)
    scope = requested_run.get()
    if not floor and scope and scope[0] == workspace_id and scope[1]:
        return f"{marked}-r{hashlib.sha256(scope[1].encode()).hexdigest()[:16]}"
    return f"{marked}-{floor:x}" if floor else marked


def projection_key(workspace_id: UUID) -> tuple[UUID, str | None]:
    scope = requested_run.get()
    return workspace_id, scope[1] if scope and scope[0] == workspace_id else None


def object_kind(item: Stored) -> str:
    return KIND_PREFIX + type(item).__name__.lower()


@dataclass
class Outdated:
    """What an operation makes out of date by writing ``by``: the core ids of ``ids``, for ``why``,
    and what is built on them; with no ``why``, ``by`` is their newer version and only what is
    built on them is. Marked in the transaction that writes ``by`` (``service.mark_outdated``)."""

    by: Stored
    ids: list[str]
    why: str | None = None
    marked: int = 0  # how many of ``ids`` were, once written


class WorkspaceRecord(MemoryRecord):
    """The core's record of one data Workspace: what the Study Record held, and what the
    operation running on it appends (``new_lines``). ``steps``: the steps of the latest Working
    Revision (None when the Workspace was not opened from a dataset version) and
    ``opened_from`` its dataset version (``parent_table``: its table, when the core does not
    hold it yet); an operation that changes the steps sets ``change``, and the steps are
    committed as the next revision. ``begin`` starts an operation on a record kept from the one
    before (``Projections``); ``derived`` keeps what is computed from the record as it stands
    (the ``Cleaning``, the progress), dropped once the record or the revision moves."""

    def __init__(
        self,
        lines: list[str],
        raws: dict[str, bytes],
        steps: list[dict[str, Any]] | None = None,
        opened_from: str | None = None,
        floor: int = 0,
    ) -> None:
        super().__init__()
        self.lines = list(lines)
        self.loaded = len(self.lines)
        self.raws = dict(raws)
        self.floor = floor
        self.steps = None if steps is None else [dict(s) for s in steps]
        self.opened_from = opened_from
        self.outcome: str | None = None  # the revision's outcome
        self.purpose: str | None = None  # the Workspace's purpose, from its opening
        self.parent_table: bytes | None = None  # read when the core holds no layer 1 of it yet
        self.change: str | None = None
        self.outdated: list[Outdated] = []
        #: the splits other studies of the project keep (``load``; ``seal.split_in_use``)
        self.in_use: list[Seal] = []
        self.personal = Personal()  # what the models are not sent of the data (``load``)
        #: the thresholds it starts from, before its own changes (``defaults_of``)
        self.defaults: dict[str, Any] = {}
        self._derived: dict[Hashable, tuple[Hashable, Any]] = {}

    def apart(self) -> WorkspaceRecord:
        """What the Study Record holds of it, apart: an operation running on this one neither
        sees what is done to the other nor leaves its own unwritten lines there."""
        own = WorkspaceRecord(self._lines[: self.loaded], self.raws, floor=self.floor)
        own._items = self._items[: self.loaded]
        own.tier1, own.defaults = dict(self.tier1), self.defaults
        return own

    def begin(self) -> None:
        """An operation starts: every line held is the Study Record's; the revision's fields
        are set again by the caller."""
        self.loaded = len(self.lines)
        self.steps = None
        self.opened_from = None
        self.outcome = None
        self.purpose = None
        self.parent_table = None
        self.change = None
        self.outdated = []

    def new_lines(self) -> list[str]:
        return self.lines[self.loaded :]

    def read(self, compute: Callable[[], Computed]) -> Computed:
        """``compute()`` as a read: what it appends (a clean version named as it is computed)
        leaves the record, so nothing of it is written."""
        held = len(self.lines)
        try:
            return compute()
        finally:
            self.back_to(held)

    def back_to(self, held: int) -> None:
        """What was appended after the first ``held`` lines leaves the record."""
        del self.lines[held:]
        del self._items[held:]

    def rollback(self) -> bool:
        """The lines the operation appended taken out, and what was derived dropped; False
        when the record no longer holds the lines it began with."""
        self._derived.clear()
        if len(self.lines) < self.loaded:
            return False
        del self.lines[self.loaded :]
        del self._items[self.loaded :]
        return True

    def state_key(self) -> Hashable:
        """What every derived value rests on: the lines held and the revision's fields."""
        steps = None if self.steps is None else json.dumps(self.steps, sort_keys=True, default=str)
        defaults = json.dumps(self.defaults, sort_keys=True, default=str)
        return (len(self.lines), steps, self.opened_from, self.outcome, self.purpose, defaults)

    def derived(
        self,
        name: Hashable,
        compute: Callable[[], Computed],
        key: Hashable = None,
        moves_with_lines: bool = True,
    ) -> Computed:
        """``compute()`` for the record as it stands (and ``key``), once. With
        ``moves_with_lines`` False, ``key`` alone says what the value rests on."""
        now = (self.state_key() if moves_with_lines else None, key)
        held = self._derived.get(name)
        if held is not None and held[0] == now:
            return held[1]
        made = compute()
        self._derived[name] = (now, made)
        return made


@dataclass
class Projection:
    """A Workspace's core record kept between operations, as of its data record ``seq``: the
    Study Record is append-only, so the record at a later ``seq`` is this one plus the lines
    written after it. ``rows``: how many data records the Workspace held up to ``seq``."""

    record: WorkspaceRecord
    seq: int
    rows: int
    floor: int = 0


@dataclass
class Projections:
    """The kept records of this process, by Workspace. ``built`` counts the records read from
    the Study Record from the start; ``applied`` the lines added to a kept one."""

    held: dict[tuple[UUID, str | None], Projection] = field(default_factory=dict)
    built: int = 0
    applied: int = 0

    def drop(self, workspace_id: UUID) -> None:
        self.held.pop(projection_key(workspace_id), None)

    def rollback(self, workspace_id: UUID) -> None:
        """An operation failed before its lines were written: they leave the kept record, and
        so does what was derived from them."""
        held = self.held.get(projection_key(workspace_id))
        if held is None:
            return
        if not held.record.rollback():
            self.drop(workspace_id)


def projections_of(app_state) -> Projections:
    found = getattr(app_state, "workspace_projections", None)
    if found is None:
        found = app_state.workspace_projections = Projections()
    return found


async def _bytes(file_store, key: str) -> bytes:
    try:
        chunks = [chunk async for chunk in file_store.open(key)]
    except FileNotFoundError as error:
        raise APIError(
            409,
            "DATASET_FILE_MISSING",
            "The file of this dataset version is no longer in storage; upload it again.",
        ) from error
    return b"".join(chunks)


async def _tail(db: AsyncSession, workspace_id: UUID, floor: int) -> tuple[int, int]:
    """The last ``seq`` of the Workspace's data records, and how many there are."""
    row = (
        await db.execute(
            select(func.max(StudyRecord.seq), func.count(StudyRecord.id)).where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.seq > floor,
                StudyRecord.object_kind.like(f"{KIND_PREFIX}%"),
            )
        )
    ).one()
    return int(row[0] or 0), int(row[1] or 0)


async def _raws(
    db: AsyncSession, app_state, workspace_id: UUID, lines: list[str], raws: dict[str, bytes]
) -> None:
    """The raw bytes of the data versions ``lines`` name, added to ``raws``; a parent's table
    comes from the cache by hash, so a call does not build the Intake again from its raw
    file."""
    for line in lines:
        entry = json.loads(line)
        if entry["type"] != "DatasetVersion":
            continue
        item = entry["object"]
        source = str(item.get("source") or "")
        if item["raw_sha256"] in raws or not source.startswith(SOURCE_PREFIX):
            continue
        version_ref, _, resource_name = source.removeprefix(SOURCE_PREFIX).partition("#")
        platform = await db.get(PlatformVersion, UUID(version_ref))
        if platform is not None and platform.layout == "package" and resource_name:
            resource = await db.scalar(
                select(DatasetVersionResource)
                .where(
                    DatasetVersionResource.version_id == platform.id,
                    DatasetVersionResource.sha256 == item["raw_sha256"],
                    DatasetVersionResource.name == resource_name,
                )
                .limit(1)
            )
            if resource is not None:
                from management.datasets.package import resource_bytes

                raws[item["raw_sha256"]] = await resource_bytes(app_state.file_store, resource)
        elif platform is not None and (platform.kind != "original" or platform.layout == "package"):
            # an intake or a published version: its table, read as the checks read it
            try:
                raws[item["raw_sha256"]] = await workspace_table(
                    app_state, db, workspace_id, platform
                )
            except ParentUnreadable:
                continue
        elif platform is not None and platform.storage_key:
            raws[item["raw_sha256"]] = await _bytes(app_state.file_store, platform.storage_key)


async def load(
    db: AsyncSession, app_state, workspace: Workspace, *, locked: bool = False
) -> WorkspaceRecord:
    """The core record of ``workspace``, ready for an operation (``begin``). ``locked``: for the
    operation that holds the Workspace's lock (``DataJobs.run``), the kept record itself; any
    other reader gets its own, and cannot touch the one a job works on. The record kept
    from the operation before is used as it is when no data record was written since, or with
    only the lines written since added; read from the start when it cannot be matched (a record
    it does not know of up to its ``seq``, or none kept in this process)."""
    projections = projections_of(app_state)
    floor = await data_floor(db, workspace.id)
    seq, rows = await _tail(db, workspace.id, floor)
    key = projection_key(workspace.id)
    held = projections.held.get(key)
    if held is not None and held.floor != floor:
        held = None
    if held is not None and not locked:
        held = replace(held, record=held.record.apart())
    if held is not None and (held.seq, held.rows) != (seq, rows):
        later = list(
            await db.scalars(
                core_events(workspace.id, KIND_PREFIX)
                .where(StudyRecord.seq > held.seq)
                .order_by(StudyRecord.seq.asc())
            )
        )
        if held.seq <= seq and held.rows + len(later) == rows:
            lines = core_lines(later)
            await _raws(db, app_state, workspace.id, lines, held.record.raws)
            held.record.extend(lines)
            held.seq, held.rows = seq, rows
            projections.applied += len(lines)
        else:
            held = None
    if held is None:
        found = await db.scalars(
            core_events(workspace.id, KIND_PREFIX)
            .where(StudyRecord.seq > floor)
            .order_by(StudyRecord.seq.asc())
        )
        lines = core_lines(found)
        raws: dict[str, bytes] = {}
        await _raws(db, app_state, workspace.id, lines, raws)
        held = Projection(WorkspaceRecord(lines, raws, floor=floor), seq, rows, floor)
        if locked:
            projections.held[key] = held
        # the defaults hold for the Run: read once, and again when a Run opens (``forget``)
        held.record.defaults = await defaults_of(db, workspace)
        projections.built += 1
    held.record.begin()
    held.record.in_use = await splits_beside(db, workspace)
    held.record.personal = await personal_now(db, workspace)
    held.record.known = await known(db, workspace.project_id)
    return held.record


def forget(app_state, workspace_id: UUID) -> None:
    """The kept record of ``workspace_id`` is read again at the next operation: a Run opened, and
    its defaults may differ."""
    projections_of(app_state).drop(workspace_id)


async def defaults_of(db: AsyncSession, workspace: Workspace) -> dict[str, Any]:
    """The thresholds the data Workspace starts from: what the Platform and the project set,
    as its open Run was opened with them."""
    from management.workspace.configuration import in_use

    used = await in_use(db, workspace)
    return {field: used[f"data.{field}"] for field in SETTABLE}


async def written(db: AsyncSession, app_state, workspace_id: UUID, record: WorkspaceRecord) -> None:
    """The operation's lines are written (``flush``): the kept record now stands at the
    Workspace's last data record."""
    held = projections_of(app_state).held.get(projection_key(workspace_id))
    if held is None or held.record is not record:
        return
    floor = await data_floor(db, workspace_id)
    if held.floor != floor:
        projections_of(app_state).drop(workspace_id)
        return
    held.seq, held.rows = await _tail(db, workspace_id, floor)
    record.loaded = len(record.lines)


#: Core objects whose later versions are the same Workspace object: its life (proposed, then
#: approved or rejected) by transitions, a new claim ("corrected") by a new version.
LINEAGES = (Feature, Pattern)
STATES = {
    "proposed": "proposed",
    "approved": "approved",
    "rejected": "rejected",
}


def _summary(item: Stored) -> str:
    match item:
        case Feature():
            return (
                f"Feature {item.name} = {item.formula}: {STATES[item.state]} ({item.label}; "
                f"{claim_words(item)}; {item.runs} runs, {item.looks} looks at the outcome)."
            )
        case Pattern():
            return (
                f"Pattern on {', '.join(item.columns)}: {claim_words(item)}; "
                f"{item.runs} runs, {item.looks} looks at the outcome."
            )
        case NumberWarning():
            return f"Warning: numbers not in the cited evidence: {', '.join(item.numbers)}."
        case PhaseEntered():
            moved = f" from {item.from_phase}" if item.from_phase else ""
            why = f": {item.reason}" if item.reason else ""
            return f"Entered phase {item.phase}{moved} ({item.by}){why}."
        case PhaseSummary():
            left = f"; still open: {'; '.join(item.open)}" if item.open else ""
            return f"Summary of phase {item.phase}: {item.text}{left}"
        case Multiverse():
            return (
                f"Cleaning multiverse: {len(item.universes)} of {item.combinations} combinations, "
                f"{len(item.limitations)} limitations."
            )
        case _:
            name = type(item).__name__
            detail = {
                "Finding": lambda: f"{getattr(item, 'check')} / {getattr(item, 'kind')}",
                "CleanVersion": lambda: f"v{getattr(item, 'number')} ({getattr(item, 'branch')})",
                "Verification": lambda: getattr(item, "label"),
                "Constraint": lambda: getattr(item, "kind"),
                "Seal": lambda: f"{getattr(item, 'method')} {getattr(item, 'fraction')}",
            }.get(name)
            return f"{name}: {detail()}." if detail else f"{name}."


@dataclass
class _Life:
    """Where an object of a lineage is: its Workspace object, version and status."""

    kind: str
    root: str
    version: int
    status: str
    claim: str | None


def _place(item: Stored, lives: dict[str, _Life]) -> tuple[str, _Life, _Life | None]:
    """What ``item`` is in the Study Record: a new object (``create``), the next step of the life
    of its version (``transition``), or a new version of its object (``version``); and the place
    of the version of the same lineage it follows."""
    kind = type(item).__name__
    claim = getattr(item, "claim", None)
    status = getattr(item, "state", "proposed")
    if not isinstance(item, LINEAGES):
        return "create", _Life(kind, item.id, 1, "committed", None), None
    earlier = [b for b in item.based_on if b in lives and lives[b].kind == kind]
    if not earlier:
        first = "committed" if isinstance(item, Pattern) else status
        return "create", _Life(kind, item.id, 1, first, claim), None
    before = lives[earlier[-1]]
    # a pattern has no life of approval: a new claim or a place in the registry is a new version
    if claim != before.claim or isinstance(item, Pattern):
        return "version", _Life(kind, before.root, before.version + 1, "committed", claim), before
    return "transition", _Life(kind, before.root, before.version, status, claim), before


async def flush(
    db: AsyncSession, workspace: Workspace, record: WorkspaceRecord, actor: Actor
) -> list[dict[str, Any]]:
    """Write every object the operation appended as records of ``workspace``; returns their
    refs, in order."""
    lives: dict[str, _Life] = {}
    refs: dict[str, dict[str, Any]] = {}

    def ref(item: Stored, life: _Life) -> dict[str, Any]:
        return objects.ref(
            object_kind(item), data_id(life.root, workspace.id, record.floor), life.version
        )

    versions: list[tuple[str, int]] = []
    held = list(record.items())
    for item in held[: record.loaded]:
        lives[item.id] = _place(item, lives)[1]
        refs[item.id] = ref(item, lives[item.id])
        if isinstance(item, CoreVersion):
            versions.append((refs[item.id]["id"], 1))
    written: list[dict[str, Any]] = []
    actor_args = {
        "actor_kind": actor.kind,
        "actor_user_id": actor.user_id,
        "actor_label": actor.label,
    }
    for line, item in zip(record.new_lines(), held[record.loaded :], strict=True):
        action, life, previous = _place(item, lives)
        lives[item.id] = life
        mine = refs[item.id] = ref(item, life)
        payload = {"summary": _summary(item), "data": item.model_dump(mode="json"), CORE: line}
        if action == "transition":
            await objects.transition(
                db, workspace.project_id, mine["id"], life.version, life.status, payload=payload,
                **actor_args,
            )  # fmt: skip
        else:
            await append_record(
                db,
                workspace.id,
                kind=f"object.{life.status}",
                payload=payload,
                based_on=[refs[b] for b in item.based_on if b in refs],
                object_id=mine["id"],
                object_kind=mine["kind"],
                version=life.version,
                status=life.status,
                **actor_args,
            )
            if action == "version" and previous is not None and previous.status in OFFICIAL:
                await objects.transition(
                    db, workspace.project_id, mine["id"], previous.version, "superseded",
                    payload={"summary": f"Replaced by version {life.version}."}, **actor_args,
                )  # fmt: skip
        if isinstance(item, CoreVersion) and (mine["id"], 1) not in versions:
            # a new data version: what rests on the older ones is stale (nothing runs again)
            await objects._mark_stale(db, workspace.project_id, list(versions), mine)
            versions.append((mine["id"], 1))
        if isinstance(item, Seal):
            # the Study's seal: from now on the agent's tools that read the outcome may run
            await append_record(
                db,
                workspace.id,
                kind=SEAL_DECIDED,
                payload={
                    "summary": f"Kept {item.fraction:.0%} of the rows aside, unread, for one final "
                    "check."
                },
                refs=[mine],
                **actor_args,
            )
        if isinstance(item, PhaseEntered | PhaseSummary):
            # the change of phase as the Study Record names it: the current phase is the
            # phase of the last ``phase.entered``
            await append_record(
                db,
                workspace.id,
                kind=PHASE_ENTERED if isinstance(item, PhaseEntered) else PHASE_SUMMARY,
                payload={"summary": payload["summary"], **item.model_dump(mode="json")},
                refs=[mine],
                **actor_args,
            )
        written.append(mine)
    return written


async def facts_of(db: AsyncSession, workspace: Workspace, until: int | None = None) -> dict:
    """What this data Workspace hands on of its data (``logos_data.facts``), as its record stands
    up to ``until``: what a Workspace downstream reads when no package of it is frozen yet."""
    record = MemoryRecord()
    if until is None:
        floor = await data_floor(db, workspace.id)
        record.lines = await replay(db, workspace.id, KIND_PREFIX, after=floor)
    else:
        # A pinned handoff belongs to the run that wrote it, even if runs interleaved.
        from management.workspace.runs import run_holding

        run = await run_holding(db, workspace.id, until)
        floor = run.start_seq if run and (run.data.get("plan") or {}).get("fresh_data") else 0
        query = (
            core_events(workspace.id, KIND_PREFIX)
            .where(StudyRecord.seq > floor, StudyRecord.seq <= until)
            .execution_options(include_all_runs=True)
        )
        if run is None:
            query = query.where(StudyRecord.run_id.is_(None))
        else:
            query = query.where(StudyRecord.run_id == run.id)
        record.lines = core_lines(await db.scalars(query.order_by(StudyRecord.seq)))
    record.known = await known(db, workspace.project_id)
    return shown_facts(record, (await personal_now(db, workspace)).withheld)


def shown_facts(record, hidden: frozenset[str]) -> dict:
    """The facts, without the findings and the steps on a column of personal data."""
    facts = data_facts(record)
    return {**facts, **{k: shown(facts[k], hidden) for k in ("findings", "cleaning")}}
