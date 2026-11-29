"""The partition ledger: which part of a dataset file's rows a lock fixed and an unseal opened.

A part is ``(dataset sha256, split mask digest, part)``. A confirmatory seal writes it ``sealed``;
the unseal of the results held for it appends ``unsealed`` with the run that opened it. The
ledger is part of the project record, so it is append-only, and it spans every project: a look at
the rows spends them whoever looked. Seal creation reads it and refuses a confirmatory seal on a
part that is already unsealed; the experiment design stage reads the same facts in its project
views before the researcher locks. Nothing else decides this."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

from logos_contract.artifacts import PARTITION_SPENT, PartitionPart, PartitionState, PartitionView
from sqlalchemy import or_, select

from management.core.errors import APIError
from management.datasets.models import DatasetVersion, same_data_as
from management.research.models import ProjectRecord, ResearchRun

KIND = "partition"
#: The part a confirmatory seal fixes and an unseal opens.
CONFIRMATION: PartitionPart = "confirmation"
#: The rows of a record written when the split of the run was not known.
UNKNOWN_ROWS = "unknown"
#: The reason sent with the refusal of a confirmatory seal on a spent part.
REFUSED_REASON = "M05.PARTITION_SPENT"


@dataclass(frozen=True)
class Spent:
    """Why a part cannot be confirmed on again: the rule, the part, and the earlier runs of the
    same project that unsealed it (the runs of other projects only add to ``count``)."""

    rule: str
    part: str
    run_ids: list[str] = field(default_factory=list)
    count: int = 0

    def detail(self) -> dict:
        return {"rule": self.rule, "part": self.part, "run_ids": self.run_ids, "count": self.count}

    def error(self) -> APIError:
        return APIError(
            409,
            "INVALID_STATE",
            f"The {self.part} rows of this file were already opened by {self.count} earlier "
            "run(s), so a test on them confirms nothing. Lock an exploratory plan instead, or "
            "start again from a new version of the file.",
            reason=REFUSED_REASON,
            detail=self.detail(),
        )


async def append(
    db,
    run: ResearchRun,
    *,
    part: PartitionPart,
    state: PartitionState,
    snapshot_sha256: str,
    rows: str,
) -> bool:
    """Write the fact that ``part`` of ``rows`` reached ``state`` in ``run``; False when the same
    run wrote it already."""
    key = f"partition:{snapshot_sha256}:{rows}:{part}:{state}:{run.id}"
    if await db.scalar(select(ProjectRecord.id).where(ProjectRecord.dedupe_key == key)):
        return False
    now = datetime.now(UTC)
    db.add(
        ProjectRecord(
            id=uuid4(),
            project_id=run.project_id,
            run_id=run.id,
            kind=KIND,
            snapshot_sha256=snapshot_sha256,
            rows=rows,
            observed_at=now,
            recorded_at=now,
            source="code",
            payload={"part": part, "status": state},
            dedupe_key=key,
        )
    )
    await db.flush()
    return True


async def _records(db, snapshot_sha256: str) -> list[ProjectRecord]:
    """The ledger records of the same data as ``snapshot_sha256``: a file whose bytes differ but
    whose content is the same spends the same rows (the one test is ``same_data_as``)."""
    content = await db.scalar(
        select(DatasetVersion.content_sha256)
        .where(DatasetVersion.sha256 == snapshot_sha256, DatasetVersion.content_sha256.is_not(None))
        .limit(1)
    )
    files = select(DatasetVersion.sha256).where(same_data_as(snapshot_sha256, content))
    found = await db.scalars(
        select(ProjectRecord)
        .where(
            ProjectRecord.kind == KIND,
            or_(
                ProjectRecord.snapshot_sha256 == snapshot_sha256,
                ProjectRecord.snapshot_sha256.in_(files),
            ),
        )
        .order_by(ProjectRecord.recorded_at)
    )
    return list(found)


async def spent_part(
    db,
    run: ResearchRun,
    *,
    snapshot_sha256: str,
    part: PartitionPart = CONFIRMATION,
    own: bool = False,
) -> Spent | None:
    """The refusal of a confirmatory seal for ``run`` on ``part``, or None when no other run
    unsealed it. Any unseal of the same data spends it, whatever split drew the rows: a different
    split of the same rows overlaps the opened part, and an unseal whose split is not known spent
    some of them. The run's own unseal is not counted for a seal: a lock after it is not
    confirmatory. ``own`` counts it: code that is about to read the part confirms nothing once
    any run, this one included, opened it."""
    earlier = [
        r
        for r in await _records(db, snapshot_sha256)
        if (r.payload or {}).get("status") == "unsealed"
        and (r.payload or {}).get("part") == part
        and (own or r.run_id != run.id)
    ]
    if not earlier:
        return None
    own = sorted({str(r.run_id) for r in earlier if r.project_id == run.project_id})
    return Spent(PARTITION_SPENT, part, own, len({r.run_id for r in earlier}))


async def partition_views(db, run: ResearchRun, snapshot_sha256: str | None) -> list[PartitionView]:
    """The ledger of the rows of ``snapshot_sha256`` as ``run``'s project may see it: each part
    that was sealed or unsealed, with the runs of the project that unsealed it."""
    if snapshot_sha256 is None:
        return []
    found = await _records(db, snapshot_sha256)
    parts: dict[tuple[str, str], list[ProjectRecord]] = {}
    for record in found:
        part = (record.payload or {}).get("part")
        if record.rows and isinstance(part, str):
            parts.setdefault((record.rows, part), []).append(record)
    views = []
    for (rows, part), records in sorted(parts.items()):
        opened = [r for r in records if (r.payload or {}).get("status") == "unsealed"]
        views.append(
            PartitionView(
                snapshot_sha256=snapshot_sha256,
                rows=rows,
                part=part,  # type: ignore[arg-type]  # written by `append` from a Literal
                state="unsealed" if opened else "sealed",
                run_ids=sorted({str(r.run_id) for r in opened if r.project_id == run.project_id}),
                count=len({r.run_id for r in opened}),
            )
        )
    return views
