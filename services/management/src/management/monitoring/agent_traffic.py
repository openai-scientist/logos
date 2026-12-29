"""The model calls of the Workspace agents, read from what the agents already leave behind.

The agents call their model directly, not through the model gateway, so the gateway's events do not
show them. Answered calls come from the cost ledger: a report's ``source_key`` carries how many
calls its turn has made so far, a running total, so each report counts only what it added. A turn
the provider refused, after the runtime's own retries, is one failed call: its Study Record ends
with the reason ``provider_unavailable``.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import urlsplit

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.clock import as_utc
from management.monitoring.models import MonitoringEvent
from management.research.models import CostEntry, ModelProfile
from management.workspace.models import AgentSession, StudyRecord
from management.workspace.run_counts import count_stage_runs

TURN_EVENT = "agent.turn.completed"
PROVIDER_UNAVAILABLE = "provider_unavailable"
#: A turn may wait this long for its researcher; its reports before the window are read too, so
#: the first report inside it does not count the calls made before.
TURN_LOOKBACK = timedelta(days=7)


@dataclass(frozen=True)
class AgentCalls:
    """Calls of one turn's report: ``answered`` or ``failed`` ones, at the time it reported."""

    at: datetime
    model: str
    answered: int = 0
    failed: int = 0


def _reported(source_key: str) -> int:
    """The running total of ``workspace:<turn>:<calls so far>:<role>``."""
    parts = source_key.split(":")
    return int(parts[2]) if len(parts) == 4 and parts[2].isdigit() else 0


async def agent_calls(db: AsyncSession, *, start: datetime, end: datetime) -> list[AgentCalls]:
    """Every agent model call reported in ``[start, end)``, oldest first."""
    reports = (
        await db.execute(
            select(
                CostEntry.source_id,
                CostEntry.role,
                CostEntry.source_key,
                CostEntry.model,
                CostEntry.occurred_at,
            )
            .where(
                CostEntry.source == "workspace",
                CostEntry.occurred_at >= start - TURN_LOOKBACK,
                CostEntry.occurred_at < end,
            )
            .order_by(CostEntry.occurred_at, CostEntry.id)
        )
    ).all()
    calls: list[AgentCalls] = []
    counted: dict[tuple[object, str | None], int] = {}
    for source_id, role, source_key, model, occurred_at in reports:
        turn, total = (source_id, role), _reported(source_key)
        added = max(total - counted.get(turn, 0), 0)
        counted[turn] = max(total, counted.get(turn, 0))
        if added and as_utc(occurred_at) >= start:
            calls.append(AgentCalls(as_utc(occurred_at), model or "Unknown model", answered=added))
    refused = await db.execute(
        select(StudyRecord.created_at, StudyRecord.payload["model"].as_string())
        .where(
            StudyRecord.kind == "turn.finished",
            StudyRecord.created_at >= start,
            StudyRecord.created_at < end,
            StudyRecord.payload["reason"].as_string() == PROVIDER_UNAVAILABLE,
        )
        .execution_options(include_all_runs=True)
    )
    calls += [AgentCalls(as_utc(at), model or "Unknown model", failed=1) for at, model in refused]
    return sorted(calls, key=lambda call: call.at)


async def agent_model_ms(
    db: AsyncSession, *, environment: str, start: datetime, end: datetime
) -> float:
    """The time the agents' answered calls took in ``[start, end)``, in ms."""
    rows = await db.scalars(
        select(MonitoringEvent.attributes).where(
            MonitoringEvent.environment == environment,
            MonitoringEvent.event_type == TURN_EVENT,
            MonitoringEvent.created_at >= start,
            MonitoringEvent.created_at < end,
        )
    )
    return sum(float(row.get("model_ms") or 0) for row in rows if row and row.get("requests"))


async def provider_hosts(db: AsyncSession) -> dict[str, str]:
    """The host each saved model is served from."""
    rows = await db.execute(select(ModelProfile.model, ModelProfile.base_url))
    return {model: urlsplit(url).hostname or url for model, url in rows if url}


async def runs_by_state(db: AsyncSession) -> Counter[str]:
    """How many runs have an agent ``running`` now, and how many wait for a person
    (``waiting_approval``). A run with both counts as running."""
    rows = await db.execute(
        select(AgentSession.workspace_id, AgentSession.run_id, AgentSession.status).where(
            AgentSession.status.in_(("running", "waiting_approval"))
        )
    )
    states: dict[tuple[object, str | None], str] = {}
    for workspace_id, run_id, status in rows:
        run = (workspace_id, run_id)
        states[run] = "running" if "running" in (status, states.get(run)) else status
    return Counter(states.values())


async def runs_by_stage(db: AsyncSession) -> Counter[tuple[str, str]]:
    """How many runs of each stage are ``completed``, ``working``, ``open`` or ``ended``, over the
    projects not archived. Counts only: an admin does not read the research."""
    totals: Counter[tuple[str, str]] = Counter()
    for runs, count in (await count_stage_runs(db)).items():
        totals[(runs.kind, runs.state)] += count
    return totals
