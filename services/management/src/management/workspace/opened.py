"""Which rows kept aside somebody in the project already opened, by the original row and not by
the id of the split: opening 20% of a table and splitting it again at 30% leaves the overlap seen.
Question, Design and Execution all read ``rows_opened``, so one split has one answer.

An opening names the seal it opened. Two seals over the same rows are compared row by row, from
the positions written with each publication (``positions``). Where a row cannot be followed (a
version published before the positions were written, the rows in another order, a split made on a
table derived from the opened one), every row counts as seen: a confirmation is never claimed on
rows nobody can show unopened."""

from __future__ import annotations

import base64
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

import numpy as np
from logos_data.objects import Constraint, Look, Seal, Stored
from logos_data.objects import DatasetVersion as CoreVersion
from logos_data.reads import UNSEALED
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.holdings import SOURCE_PREFIX
from management.datasets.models import SEALED_POSITIONS, Dataset, DatasetVersion
from management.explore.models import ProjectExploreSession, ProjectExploreStep
from management.workspace import objects, runs
from management.workspace.exposure import EXPLORATION, RECIPE
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import CORE, parse

#: the records of an opening: by an Explore confirmation, or by an Execution family's
EXPLORED, CONFIRMED = "explore.confirmation_opened", "execution.seal_opened"
OPENINGS = (EXPLORED, CONFIRMED)
#: the record of a run of Execution that ended; with ``result_sha256``, its result was read
RUN_DONE = "execution.run_done"
#: the record of a family read together by its locked rules: its final check is over
READ = "execution.read"
#: the record of a table an Explore question read
LOOK = "explore.look"
#: said with every initial conclusion: what it is, and what stands beside it
NOT_READ_HERE = (
    "It was not checked on data it has not seen: it rests on the rows used to find it, and the "
    "decision to stop here came after seeing it."
)


#: why some of the rows kept aside spend them all
AS_ONE = "the rows kept aside confirm only as a whole"


@dataclass(frozen=True)
class Opened:
    """``rows``: how many of the rows kept aside were opened, None when they cannot be told apart.
    ``same_split``: they were opened under this very split; ``recorded``: by an opening, not only
    by a read of every row. ``study``: another study of the project read them."""

    rows: int | None
    same_split: bool
    recorded: bool = True
    study: bool = False

    @property
    def text(self) -> str:
        """What happened to these rows, for whoever plans or reads a check on them."""
        if self.study:
            return "another study of this project already saw " + (
                "these rows" if self.rows is None else f"{self.rows} of these rows, and {AS_ONE}"
            )
        if self.same_split:
            return "these rows were already opened in this project"
        if self.rows is None:
            return ("another split of the same data was opened, and which of these rows it held "
                    "cannot be told")  # fmt: skip
        return (
            f"{self.rows} of these rows were opened under another split of the same data, and "
            + AS_ONE
        )


def positions(mask: np.ndarray) -> str:
    """The rows of a split table that are kept aside, one bit each."""
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode()


def mask_of(kept: str) -> np.ndarray:
    """``positions`` read back, with up to seven zeros past the last row."""
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(kept)), dtype=np.uint8))


def _same_table(a: Seal, b: Seal | CoreVersion) -> bool:
    """Both are of one table, its rows in one order."""
    return a.rows == b.rows and (a.tier1_sha256 == b.tier1_sha256 or a.raw_sha256 == b.raw_sha256)


def sealed_by(version: DatasetVersion, contract: Mapping[str, Any] | None = None) -> str | None:
    """The seal that keeps rows of a published version aside, as its record or its contract
    says; None when none does."""
    details = version.source_details or {}
    if part := details.get("seal_part"):
        return str(part["seal_id"])
    rules = (contract or details.get("research_contract") or {}).get("constraints") or []
    named = [str(c.get("value")) for c in rules if c.get("kind") == "sealed_part"]
    # an older contract also named the seals changed before any look, the one in force last
    return named[-1] if named else None


async def _parts(db: AsyncSession, project_id: UUID) -> dict[str, list[DatasetVersion]]:
    """The published versions of each seal."""
    found: dict[str, list[DatasetVersion]] = {}
    for version in await db.scalars(
        select(DatasetVersion).join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project_id, DatasetVersion.kind == "published")
    ):  # fmt: skip
        if seal_id := sealed_by(version):
            found.setdefault(seal_id, []).append(version)
    return found


@dataclass
class _Data:
    """What the record of one data Workspace holds of its tables."""

    versions: list[CoreVersion] = field(default_factory=list)
    seals: dict[str, tuple[Seal, datetime]] = field(default_factory=dict)
    looks: list[Look] = field(default_factory=list)
    outcomes: list[Constraint] = field(default_factory=list)

    def of(self, seal: Seal) -> list[CoreVersion]:
        """Its versions of the table of ``seal``, whatever the order of their rows."""
        tables = {s.tier1_sha256 for s, _ in self.seals.values()
                  if seal.rows_sha256 and s.rows_sha256 == seal.rows_sha256}  # fmt: skip
        return [v for v in self.versions if v.tier1_sha256 in tables or _same_table(seal, v)]

    def declared(self, versions: list[CoreVersion]) -> set[str]:
        ids = {v.id for v in versions}
        return {name for c in self.outcomes if ids & set(c.based_on) for name in c.columns}

    @property
    def in_force(self) -> list[tuple[Seal, datetime]]:
        """Its seals, but those changed before any look."""
        replaced = {b for s, _ in self.seals.values() for b in s.based_on}
        return [(s, at) for s, at in self.seals.values() if s.id not in replaced]


_CORE = {f"data.{t.__name__.lower()}" for t in (CoreVersion, Seal, Look, Constraint)}


async def _data_of(db: AsyncSession, project_id: UUID, kinds: Iterable[str]) -> dict[UUID, _Data]:
    """The data Workspaces of the project."""
    found: dict[UUID, _Data] = {}
    for workspace_id, at, payload in await db.execute(
        select(StudyRecord.workspace_id, StudyRecord.created_at, StudyRecord.payload)
        .where(StudyRecord.study_id == project_id, StudyRecord.object_kind.in_(kinds))
        .order_by(StudyRecord.created_at, StudyRecord.seq)
        .execution_options(include_all_runs=True)
    ):  # fmt: skip
        if CORE not in payload:  # a deleted dataset leaves its seal with no core line
            continue
        item: Stored = parse(payload[CORE])
        data = found.setdefault(workspace_id, _Data())
        if isinstance(item, CoreVersion):
            data.versions.append(item)
        elif isinstance(item, Seal):
            data.seals.setdefault(item.id, (item, at))
        elif isinstance(item, Look):
            data.looks.append(item)
        elif isinstance(item, Constraint) and item.kind == "outcome":
            data.outcomes.append(item)
    return found


async def splits_beside(db: AsyncSession, workspace: Workspace) -> list[Seal]:
    """The splits the other data Workspaces of the project keep, the first decided first."""
    beside = await _data_of(db, workspace.project_id, ["data.seal"])
    held = [x for w, data in beside.items() if w != workspace.id for x in data.in_force]
    return [s for s, _ in sorted(held, key=lambda x: x[1]) if s.method != "none"]


def _sources(data: Iterable[_Data], seal: Seal) -> set[UUID]:
    """The dataset versions the table of ``seal`` was read from."""
    named = (v.source.removeprefix(SOURCE_PREFIX).partition("#")[0]
             for d in data for v in d.of(seal) if v.source.startswith(SOURCE_PREFIX))  # fmt: skip
    return {UUID(name) for name in named}


async def _raw_reads(
    db: AsyncSession, steps: list[dict[str, Any]], sources: set[UUID], read: set[str]
) -> bool:
    """Whether project Explore read every row of ``sources``, or of the raw file of one, with a
    column of ``read``, before they were sealed or after."""
    raws = await db.scalars(
        select(DatasetVersion.parent_version_id)
        .where(DatasetVersion.id.in_(sources), DatasetVersion.kind == "intake")
    )  # fmt: skip
    ids = {str(x) for x in (*sources, *raws)}
    return any(
        table.get("dataset_version_id") in ids
        and table.get("part") != EXPLORATION
        and not (table.get("columns") and read.isdisjoint(table["columns"]))
        for table in steps
    )


def _seen_beside(
    own: Seal, read: set[str], data: Mapping[UUID, _Data],
    versions: Mapping[str, list[DatasetVersion]],
) -> Opened | None:  # fmt: skip
    """What the other data Workspaces on the table of ``own`` saw of its kept rows: a look at a
    column of ``read``, or its table read with one of them as an ordinary column."""
    holders = {w for w, d in data.items() if own.id in d.seals}
    mine = _kept(versions.get(own.id, []))
    seen: np.ndarray | None = None
    for workspace_id, beside in data.items():
        table = beside.of(own)
        if holders == {workspace_id} or not table:
            continue
        seals = {s.id: s for s, _ in beside.seals.values()}
        parts: list[Seal | None] = []  # the exploration rows of a seal, or every row
        for look in beside.looks:
            if read.isdisjoint(look.columns):
                continue
            seal = seals.get(look.seal)
            if seal is None and (look.seal != UNSEALED or look.rows_read != own.rows):
                continue
            if seal is None or look.rows_digest != seal.exploration_digest:
                parts.append(None)
            elif seal.rows_sha256 == own.rows_sha256 or _same_table(own, seal):
                parts.append(seal)
        if read - beside.declared(table):
            parts.append(None)
        for part in parts:
            if part is None:
                return Opened(None, same_split=False, study=True)
            if _same_table(own, part) and part.confirmation_digest == own.confirmation_digest:
                continue
            theirs = _kept(versions.get(part.id, [])) if _same_table(own, part) else None
            if mine is None or theirs is None or len(mine) != len(theirs):
                return Opened(None, same_split=False, study=True)
            seen = 1 - theirs if seen is None else seen | (1 - theirs)
    overlap = 0 if mine is None or seen is None else int((mine & seen).sum())
    return Opened(overlap, same_split=False, study=True) if overlap else None


async def _read_whole(
    db: AsyncSession, project_id: UUID, versions: Mapping[str, list[DatasetVersion]],
    data: Mapping[UUID, _Data], steps: list[dict[str, Any]],
) -> set[str]:  # fmt: skip
    """The seals of ``versions`` whose every row was read with no opening recorded: by an older
    Explore cell or project Explore step, or by a data Workspace opened or checked on one."""
    if not versions:
        return set()
    of_study = (
        select(StudyRecord.payload)
        .where(StudyRecord.study_id == project_id)
        .execution_options(include_all_runs=True)
    )
    read = {
        table.get("dataset_version_id")
        for table in [*await db.scalars(of_study.where(StudyRecord.kind == LOOK)), *steps]
        if table.get("part") != EXPLORATION
    }
    for payload in await db.scalars(of_study.where(StudyRecord.object_kind == RECIPE)):
        made = payload.get("data") or {}
        read |= {made.get("opened_from_version_id"),
                 *(x.get("version_id") for x in made.get("inputs") or [])}  # fmt: skip
    read |= {v.source.removeprefix(SOURCE_PREFIX).partition("#")[0]
             for d in data.values() for v in d.versions}  # fmt: skip
    return {seal for seal, held in versions.items() if any(str(v.id) in read for v in held)}


async def line_root(db: AsyncSession, version: DatasetVersion) -> UUID:
    """The raw file a version comes from: each raw file is one line of the lineage."""
    current_version = version
    while current_version.parent_version_id is not None:
        parent = await db.get(DatasetVersion, current_version.parent_version_id)
        if parent is None:
            break
        current_version = parent
    return current_version.id


async def _roots(
    db: AsyncSession, versions: list[DatasetVersion], seal: Seal | None, data: Iterable[_Data]
) -> set[UUID]:
    """The raw files a seal's rows come from, by its publications or, with none, by the versions
    its table was read from."""
    if not versions and seal is not None:
        found = [await db.get(DatasetVersion, i) for i in _sources(data, seal)]
        versions = [v for v in found if v is not None]
    return {await line_root(db, v) for v in versions}


def _kept(versions: list[DatasetVersion]) -> np.ndarray | None:
    parts = [(v.source_details or {}).get("seal_part") or {} for v in versions]
    held: list[Any] = [part.get(SEALED_POSITIONS) for part in parts]
    return next((mask_of(x) for x in held if x), None)


async def _over(db: AsyncSession, opening: StudyRecord, read: list[StudyRecord]) -> bool:
    """Whether the final check that opened rows is over: its plan was read since, in any version
    and any Run, or its Run ended and no open one works on that plan."""
    here, plan = opening.workspace_id, (opening.payload.get("family") or {}).get("object_id")
    if any(
        r.workspace_id == here
        and (r.payload.get("family") or {}).get("object_id") == plan
        and r.seq > opening.seq
        for r in read
    ):
        return True
    held = await runs.run_holding(db, here, opening.seq)
    now = await runs.open_run(db, here)
    return bool(held and held.finished) and not (
        now and plan in {i["object_id"] for i in now.data["inputs"]}
    )


async def may_be_read(db: AsyncSession, project_id: UUID, seal_id: str) -> bool:
    """Whether the rows kept aside by ``seal_id`` may be read beside a study: opened in Explore
    with a reason, or by a final check that is over (``_over``). ``rows_opened`` says what a check
    on them is worth, never who may read them: between an opening and its own result nobody else
    looks, and each check that opened unseen rows waits for its own."""
    rows = list(await db.scalars(select(StudyRecord).where(
        StudyRecord.study_id == project_id, StudyRecord.kind.in_((*OPENINGS, READ)))
        .execution_options(include_all_runs=True)))  # fmt: skip
    mine = [r for r in rows if r.kind != READ and r.payload.get("seal_id") == seal_id]
    read = [r for r in rows if r.kind == READ]
    over = [r.kind == EXPLORED or await _over(db, r, read) for r in mine]
    return any(over) and all(
        x or r.payload.get("opened_before") for x, r in zip(over, mine, strict=True)
    )


async def outcome_read(
    db: AsyncSession, project_id: UUID, data: dict[str, Any], outcome: str | None
) -> bool:
    """Whether a finished run of any plan read every row of these data with this outcome: where no
    row is kept aside, that is the look a confirmation must come before. A corrected version holds
    the rows of the one before (``line_root``). A run that failed read out nothing."""

    async def line(held: dict[str, Any]) -> str:
        named = held.get("publication_id")  # none: the plan reads its Data Workspace directly
        version = await db.get(DatasetVersion, UUID(named)) if named else None
        return held["clean_version_id"] if version is None else str(await line_root(db, version))

    read = set()
    for p in await db.scalars(
        select(StudyRecord.payload).where(
            StudyRecord.study_id == project_id, StudyRecord.kind == RUN_DONE,
            StudyRecord.payload["result_sha256"].as_string().is_not(None),
        ).execution_options(include_all_runs=True)
    ):  # fmt: skip
        handed = await objects.creation(
            db, project_id, p["family"]["object_id"], p["family"]["version"], any_run=True
        )
        for m in handed.payload["data"]["members"] if handed is not None else ():
            held, chosen = m["protocol"]["data"], m["protocol"]["decisions"]
            theirs = chosen.get("outcome") or held.get("outcome")
            if m["design_id"] == p["design"] and not held.get("sealed") and theirs == outcome:
                read.add(await line(held))
    return bool(read) and await line(data) in read


async def refuse_kept(
    db: AsyncSession, project_id: UUID, versions: Iterable[DatasetVersion | None]
) -> None:
    """Refuse a new data Workspace a publication with rows kept aside, until they
    ``may_be_read``: it reads every row and draws a split of its own."""
    for version in versions:
        seal_id = version and sealed_by(version)
        if seal_id and not await may_be_read(db, project_id, seal_id):
            raise APIError(
                409, "ROWS_KEPT_ASIDE", "These data have rows kept aside: revise them in their "
                "own Data Workspace, combine the intakes they come from instead, open the kept "
                "rows with a reason in Explore, or run the final check first.",
            )  # fmt: skip


@dataclass(frozen=True)
class Reads:
    """What the project's records say was read, taken once for the seals of one request."""

    recorded: set[str]
    whole: set[str]
    versions: dict[str, list[DatasetVersion]]
    data: dict[UUID, _Data]
    steps: list[dict[str, Any]]


async def reads_of(db: AsyncSession, project_id: UUID) -> Reads:
    recorded = set(
        await db.scalars(
            select(StudyRecord.payload["seal_id"].as_string())
            .where(StudyRecord.study_id == project_id, StudyRecord.kind.in_(OPENINGS))
            .distinct()
            .execution_options(include_all_runs=True)
        )
    ) - {None}
    versions = await _parts(db, project_id)
    data = await _data_of(db, project_id, _CORE)
    explored = await db.scalars(
        select(ProjectExploreStep.tables).join(ProjectExploreSession)
        .where(ProjectExploreSession.project_id == project_id)
    )  # fmt: skip
    steps = [table for tables in explored for table in tables or []]
    whole = await _read_whole(db, project_id, versions, data, steps)
    return Reads(recorded, whole, versions, data, steps)


async def rows_opened(
    db: AsyncSession, project_id: UUID, seal_id: str, outcome: str | None = None,
    reads: Reads | None = None,
) -> Opened | None:  # fmt: skip
    """Whether rows kept aside by ``seal_id`` were seen in the project, None when none was:
    opened (by the first final check of any study that keeps them), read whole, or read by another
    study with the ``outcome`` (by default every outcome declared where the seal was made)."""
    reads = reads or await reads_of(db, project_id)
    recorded, versions, data = reads.recorded, reads.versions, reads.data
    ids = recorded | reads.whole
    if seal_id in ids:
        return Opened(None, same_split=True, recorded=seal_id in recorded)
    seals = {s.id: s for d in data.values() for s, _ in d.seals.values()}
    own = seals.get(seal_id)
    if ids and (opened := await _opened_beside(db, seal_id, ids, seals, versions, data)):
        return opened
    if own is not None:
        holders = [d for d in data.values() if seal_id in d.seals]
        read = {outcome} if outcome else {n for d in holders for n in d.declared(d.of(own))}
        if await _raw_reads(db, reads.steps, _sources(holders, own), read):
            return Opened(None, same_split=True, recorded=False)
        return _seen_beside(own, read, data, versions)
    return None


async def _opened_beside(
    db: AsyncSession, seal_id: str, ids: set[str], seals: Mapping[str, Seal],
    versions: Mapping[str, list[DatasetVersion]], data: Mapping[UUID, _Data],
) -> Opened | None:  # fmt: skip
    """What opening the other seals ``ids`` showed of the rows ``seal_id`` keeps."""
    own = seals.get(seal_id)
    mine = _kept(versions.get(seal_id, []))
    roots = await _roots(db, versions.get(seal_id, []), own, data.values())
    seen: np.ndarray | None = None
    for other in sorted(ids):
        theirs, held = seals.get(other), versions.get(other, [])
        if own is not None and theirs is not None and _same_table(own, theirs):
            kept = _kept(held)
            if mine is None or kept is None or len(mine) != len(kept):
                return Opened(None, same_split=False)
            seen = kept if seen is None else seen | kept
            continue
        same_rows = own and theirs and own.rows_sha256 and own.rows_sha256 == theirs.rows_sha256
        others = await _roots(db, held, theirs, data.values())
        if same_rows or not (roots and others) or roots & others:
            return Opened(None, same_split=False)
    if mine is None or seen is None or not (overlap := int((mine & seen).sum())):
        return None
    return Opened(overlap, same_split=False)
