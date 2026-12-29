"""Write model token usage to the ledger, in the transaction that learns about it.

A Workspace turn reports running totals. Each entry stores only the increase since the entries
already written for the same source and role, so summing a month's entries gives what was
used in it. Every entry has a `source_key` that names the report it came from: a replayed
report is skipped by the unique key instead of being counted twice.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.research.credits import credits_for, freeze_if_over
from management.research.models import CostEntry
from management.research.platform_settings import load_platform_settings, rate_card_version
from management.research.project_budget import send_budget_alerts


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


async def record_workspace_usage(
    db: AsyncSession,
    project_id: UUID,
    turn_id: UUID,
    *,
    user_id: UUID | None,
    report: int,
    role: str,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
) -> None:
    """Record a Workspace agent turn's usage report: the turn's running totals for its role,
    booked on ``user_id``, whose turn it is.

    A turn that waited for the researcher reports again when it goes on, with the totals of the
    whole turn, so only what goes past the recorded totals is booked. ``report`` numbers the
    report (the model calls counted so far): a replayed report is skipped.
    """
    done_in, done_out = (await _recorded(db, turn_id)).get(role, (0, 0))
    added_in, added_out = max(input_tokens - done_in, 0), max(output_tokens - done_out, 0)
    if not (added_in or added_out):
        return
    row = {
        "id": uuid4(),
        "project_id": project_id,
        "user_id": user_id,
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


async def record_explore_usage(
    db: AsyncSession,
    project_id: UUID,
    user_id: UUID | None,
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    """Record what one request of Explore used: a question, a report, a name for a file."""
    if not (input_tokens or output_tokens):
        return
    request_id = uuid4()
    row = {
        "id": uuid4(),
        "project_id": project_id,
        "user_id": user_id,
        "run_id": None,
        "source": "explore",
        "source_id": request_id,
        "source_key": f"explore:{request_id}",
        "role": "explore",
        "provider": None,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "occurred_at": datetime.now(UTC),
    }
    await _write(db, [row])
