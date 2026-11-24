"""Signals of a finished stage, and how they close.

A stage lists its signals in the metadata of its primary artifact. When a researcher accepts a
stage, the signals still open close as `accepted` with the reason in their words, or as `assumed`
when they gave none. The Platform never stops a run for a signal.

The state of a signal lives in one run event type: `signal.closed` (one per closed signal).
"""

import logging
from uuid import UUID

from logos_contract.artifacts import (
    Signal,
    SignalKind,
    SignalStatus,
)
from pydantic import ValidationError
from sqlalchemy import select

from management.research.models import RunArtifact, RunEvent
from management.research.stage_runs import append_run_event

logger = logging.getLogger(__name__)

EVENT_CLOSED = "signal.closed"


async def stage_signals(db, stage_run) -> list[Signal]:
    """The signals the stage listed in its primary artifact. An entry that does not parse is
    logged and left out: a signal never fails a stage."""
    artifact_id = (stage_run.config_snapshot or {}).get("published_artifact_id")
    artifact = await db.get(RunArtifact, UUID(artifact_id)) if artifact_id else None
    if artifact is None:
        return []
    found: list[Signal] = []
    for item in (artifact.artifact_metadata or {}).get("signals") or []:
        try:
            found.append(Signal.model_validate(item))
        except ValidationError:
            logger.warning("stage run %s lists a signal that does not parse", stage_run.id)
    return found


async def _open_signals(db, stage_run) -> list[Signal]:
    closed = await _closed_ids(db, stage_run)
    return [
        s
        for s in await stage_signals(db, stage_run)
        if s.status is SignalStatus.open and s.id not in closed
    ]


async def unresolved_signals(db, stage_run) -> list[Signal]:
    """The signals of the stage that nothing fixed or accepted: still open, or closed `assumed`
    (the run went on with the signal as an assumption)."""
    closed = await _closed_statuses(db, stage_run)
    return [
        s
        for s in await stage_signals(db, stage_run)
        if s.status in (SignalStatus.open, SignalStatus.assumed)
        and closed.get(s.id, SignalStatus.assumed.value) == SignalStatus.assumed.value
    ]


async def _closed_statuses(db, stage_run) -> dict[str, str]:
    rows = await db.scalars(
        select(RunEvent)
        .where(
            RunEvent.run_id == stage_run.research_run_id,
            RunEvent.stage_run_id == stage_run.id,
            RunEvent.type == EVENT_CLOSED,
        )
        .order_by(RunEvent.seq)
    )
    return {row.payload["signal_id"]: row.payload.get("status") for row in rows}


async def _closed_ids(db, stage_run) -> set[str]:
    return set(await _closed_statuses(db, stage_run))


def _close(db, run, stage_run, signal: Signal, status: SignalStatus, **more) -> None:
    payload = {
        "signal_id": signal.id,
        "kind": signal.kind.value,
        "status": status.value,
        "stage_key": stage_run.stage_key,
        **more,
    }
    append_run_event(db, run, stage_run, EVENT_CLOSED, payload, actor="system")


async def close_on_accept(db, run, stage_run, reason: str | None) -> None:
    """The researcher accepts the stage. Each signal still open closes `accepted` with their
    reason, or `assumed` with a gap when they gave none."""
    words = (reason or "").strip()
    for signal in await _open_signals(db, stage_run):
        if words:
            _close(db, run, stage_run, signal, SignalStatus.accepted, reason=words)
        else:
            gap = f"The {signal.kind.value} signal was accepted without a reason."
            _close(db, run, stage_run, signal, SignalStatus.assumed, gap=gap)


async def accepted_blind_end_reason(db, run) -> str | None:
    """The researcher's latest reason for accepting a `beyond_registered_branch` signal in this
    run, or None."""
    await db.flush()  # the accept that closed it may not be written yet
    rows = await db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run.id, RunEvent.type == EVENT_CLOSED)
        .order_by(RunEvent.seq.desc())
    )
    for row in rows:
        if (
            row.payload.get("kind") == SignalKind.beyond_registered_branch.value
            and row.payload.get("status") == SignalStatus.accepted.value
        ):
            return row.payload["reason"]
    return None
