"""Write model token usage to the ledger, in the transaction that learns about it.

Engines report running totals. Each entry stores only the increase since the entries
already written for the same source and role, so summing a month's entries gives what was
used in it. Every entry has a `source_key` that names the report it came from: a replayed
report is skipped by the unique key instead of being counted twice.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.research.credits import credits_for, freeze_if_over
from management.research.models import CostEntry, CostLedgerStart, ResearchRun, StageRun
from management.research.platform_settings import load_platform_settings, rate_card_version
from management.research.project_budget import send_budget_alerts


@dataclass(frozen=True)
class Part:
    """What one model role used in a report."""

    role: str
    provider: str | None
    model: str | None
    input_tokens: int
    output_tokens: int


async def _write(db: AsyncSession, rows: list[dict]) -> None:
    if not rows:
        return
    # Valued once, under the rate card in force now; a later rate never revalues a row. A row
    # is charged the rounded-up total of its source and role minus the rounded-up total before
    # it, so many small reports cost what one report of their sum would, not one credit each.
    rate = (await load_platform_settings(db)).credits_per_million_tokens
    version = await rate_card_version(db)
    before = {source: await _recorded(db, source) for source in {r["source_id"] for r in rows}}
    for row in rows:
        done = sum(before[row["source_id"]].get(row["role"], (0, 0)))
        tokens = row["input_tokens"] + row["output_tokens"]
        credits = credits_for(done + tokens, rate) - credits_for(done, rate)
        row.update(credits=credits, rate_card_version=version)
    insert = pg_insert if db.bind.dialect.name == "postgresql" else sqlite_insert
    await db.execute(
        insert(CostEntry).values(rows).on_conflict_do_nothing(index_elements=["source_key"])
    )
    await send_budget_alerts(db, rows[0]["project_id"])
    await freeze_if_over(db, rows[0]["project_id"])


async def _recorded(db: AsyncSession, source_id: UUID) -> dict[str, tuple[int, int]]:
    rows = await db.execute(
        select(
            CostEntry.role,
            func.coalesce(func.sum(CostEntry.input_tokens), 0),
            func.coalesce(func.sum(CostEntry.output_tokens), 0),
        )
        .where(CostEntry.source_id == source_id)
        .group_by(CostEntry.role)
    )
    return {role: (int(i), int(o)) for role, i, o in rows.all()}


async def _when(db: AsyncSession, source_id: UUID, created_at: datetime | None) -> datetime:
    """When to book a source's usage. A source older than the ledger books its first
    entry at the ledger start: that usage began before the ledger, in a month that the
    usage report already calls partial, so a later month is never charged with it."""
    now = datetime.now(UTC)
    started = await db.scalar(select(CostLedgerStart.started_at).where(CostLedgerStart.id == 1))
    if started is None or created_at is None:
        return now
    started, created_at = (t if t.tzinfo else t.replace(tzinfo=UTC) for t in (started, created_at))
    if created_at >= started:
        return now
    seen = await db.scalar(select(CostEntry.id).where(CostEntry.source_id == source_id).limit(1))
    return now if seen else started


async def record_stage_usage(
    db: AsyncSession,
    run: ResearchRun,
    stage_run: StageRun,
    *,
    source_seq: int,
    usage: dict[str, tuple[int, int]],
    tag: str | None = None,
) -> None:
    """Record a stage run's usage report: running (input, output) token totals by role.

    A total lower than what is recorded is a correction the ledger does not undo, so the engine's
    reports and the model gateway's counts may both arrive: only what goes past the higher one is
    booked. ``tag`` names a report that has no event number (a gateway call).
    """
    models = stage_run.config_snapshot.get("models", {})
    before = await _recorded(db, stage_run.id)
    parts = []
    for role, (input_tokens, output_tokens) in sorted(usage.items()):
        done_in, done_out = before.get(role, (0, 0))
        model = models.get(role, {})
        parts.append(
            Part(
                role,
                model.get("provider"),
                model.get("model") or "unknown",
                max(input_tokens - done_in, 0),
                max(output_tokens - done_out, 0),
            )
        )
    when = await _when(db, stage_run.id, stage_run.created_at)
    await _write(
        db,
        [
            _row(
                run,
                "stage",
                stage_run.id,
                f"stage:{stage_run.id}:{tag or source_seq}:{p.role}",
                p,
                when,
            )
            for p in parts
            if p.input_tokens or p.output_tokens
        ],
    )


async def record_consultation_usage(
    db: AsyncSession, run: ResearchRun, consultation_id: UUID, parts: list[Part]
) -> None:
    """Record what one AI PI consultation used, by model role. Written once per role."""
    now = datetime.now(UTC)
    key = f"consultation:{consultation_id}"
    await _write(
        db,
        [
            _row(run, "consultation", consultation_id, f"{key}:{p.role}", p, now)
            for p in parts
            if p.input_tokens or p.output_tokens
        ],
    )


async def record_translation_usage(
    db: AsyncSession, run: ResearchRun, translation_id: UUID, part: Part
) -> None:
    """Record what one translation call for what a run shows used. Written once."""
    key = f"translation:{translation_id}:{part.role}"
    await _write(db, [_row(run, "translation", translation_id, key, part, datetime.now(UTC))])


async def record_workspace_usage(
    db: AsyncSession,
    project_id: UUID,
    turn_id: UUID,
    *,
    report: int,
    role: str,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
) -> None:
    """Record a Workspace agent turn's usage report: the turn's running totals for its role.

    A turn that waited for the researcher reports again when it goes on, with the totals of the
    whole turn, so only what goes past the recorded totals is booked. ``report`` numbers the
    report (the model calls counted so far): a replayed report is skipped. The turn belongs to
    no research run, so the row's ``run_id`` is empty.
    """
    done_in, done_out = (await _recorded(db, turn_id)).get(role, (0, 0))
    added_in, added_out = max(input_tokens - done_in, 0), max(output_tokens - done_out, 0)
    if not (added_in or added_out):
        return
    row = {
        "id": uuid4(),
        "project_id": project_id,
        "run_id": None,
        "source": "workspace",
        "source_id": turn_id,
        "source_key": f"workspace:{turn_id}:{report}:{role}",
        "role": role,
        "provider": None,
        "model": model,
        "input_tokens": added_in,
        "output_tokens": added_out,
        "occurred_at": datetime.now(UTC),
    }
    await _write(db, [row])


def _row(
    run: ResearchRun, source: str, source_id: UUID, key: str, part: Part, occurred_at: datetime
) -> dict:
    return {
        "id": uuid4(),
        "project_id": run.project_id,
        "run_id": run.id,
        "source": source,
        "source_id": source_id,
        "source_key": key,
        "role": part.role,
        "provider": part.provider,
        "model": part.model,
        "input_tokens": part.input_tokens,
        "output_tokens": part.output_tokens,
        "occurred_at": occurred_at,
    }
