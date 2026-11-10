"""Signal loops: the Platform reads the open signals of a finished stage and routes each by the
`signal_routes` setting.

A stage lists its signals in the metadata of its primary artifact. When a stage finishes in an
automatic run, each open signal whose route returns to the stage that found it sends that stage
back, until the loop ends. A loop ends when it fixed the signal (`handled`), when the open signals
stay the same for `loop_no_change_rounds` rounds, at the route's round cap, or at its token cap.
Every end that is not a fix records a gap and marks the signal `assumed`. When a researcher accepts
a stage, the signals still open close as `accepted` with the reason in their words, or as `assumed`
when they gave none. The Platform never stops a run for a signal.

The state of a loop lives in two run events: `signal.loop` (one per evaluation of a kind) and
`signal.closed` (one per closed signal).
"""

import hashlib
import logging
from datetime import UTC, datetime
from uuid import UUID

from logos_contract.artifacts import (
    HandledBy,
    Signal,
    SignalKind,
    SignalStatus,
)
from pydantic import ValidationError
from sqlalchemy import func, select

from management.core.errors import APIError
from management.research.models import RunArtifact, RunEvent, StageRun
from management.research.platform_settings import STAY, load_platform_settings
from management.research.stage_runs import append_run_event

logger = logging.getLogger(__name__)

#: The run param that tells the execution engine to run the locked plan although it ended blind
#: before: the researcher's reason for accepting the `beyond_registered_branch` signal.
EVENT_LOOP = "signal.loop"
EVENT_CLOSED = "signal.closed"
SEND_BACK = "send_back"
END = "end"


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


async def _loop_events(db, run, kind: str) -> list[RunEvent]:
    rows = await db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run.id, RunEvent.type == EVENT_LOOP)
        .order_by(RunEvent.seq)
    )
    return [row for row in rows if row.payload.get("kind") == kind]


def _digest(signals: list[Signal]) -> str:
    key = "|".join(sorted(f"{s.id}:{s.detail}" for s in signals))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _unchanged_streak(digests: list[str]) -> int:
    """How many rounds at the end of `digests` left the open signals as they were."""
    streak = 0
    for before, now in zip(reversed(digests[:-1]), reversed(digests[1:]), strict=True):
        if before != now:
            break
        streak += 1
    return streak


async def _loop_tokens(db, events: list[RunEvent]) -> int:
    decisions = [
        UUID(e.payload["decision_id"]) for e in events if e.payload.get("decision_id") is not None
    ]
    if not decisions:
        return 0
    return int(
        await db.scalar(
            select(func.coalesce(func.sum(StageRun.tokens_used), 0)).where(
                StageRun.origin_decision_id.in_(decisions)
            )
        )
        or 0
    )


def _close(db, run, stage_run, signal: Signal, status: SignalStatus, **more) -> None:
    payload = {
        "signal_id": signal.id,
        "kind": signal.kind.value,
        "status": status.value,
        "stage_key": stage_run.stage_key,
        **more,
    }
    append_run_event(db, run, stage_run, EVENT_CLOSED, payload, actor="system")


async def _close_handled(db, run, stage_run, open_now: list[Signal]) -> None:
    """A signal an earlier round sent back that is no longer open was fixed by the loop."""
    still_open = {s.id for s in open_now}
    kinds = {
        row.payload["kind"]
        for row in await db.scalars(
            select(RunEvent).where(RunEvent.run_id == run.id, RunEvent.type == EVENT_LOOP)
        )
    }
    already = await _closed_ids(db, stage_run)
    for kind in sorted(kinds):
        events = await _loop_events(db, run, kind)
        last = events[-1]
        if last.payload["action"] != SEND_BACK or last.stage_key != stage_run.stage_key:
            continue
        rounds = sum(1 for e in events if e.payload["action"] == SEND_BACK)
        tokens = await _loop_tokens(db, events)
        for signal_id in last.payload["signal_ids"]:
            if signal_id in still_open or signal_id in already:
                continue
            handled = HandledBy(loop=kind, round=rounds)
            append_run_event(
                db,
                run,
                stage_run,
                EVENT_CLOSED,
                {
                    "signal_id": signal_id,
                    "kind": kind,
                    "status": SignalStatus.handled.value,
                    "stage_key": stage_run.stage_key,
                    "handled_by": handled.model_dump(),
                    "tokens": tokens,
                },
                actor="system",
            )


def _note(kind: str, signals: list[Signal], actions: list[str]) -> str:
    found = "; ".join(s.detail or s.kind.value for s in signals)
    return (
        f"The {kind} signal is still open: {found}. Fix it in this round. "
        f"You may: {', '.join(actions)}."
    )


async def route_signals(db, app_state, run, stage_run) -> bool:
    """Route the open signals of the stage that just finished. Returns True when it sent the
    stage back (the caller then asks nobody about the finished stage)."""
    open_now = await _open_signals(db, stage_run)
    await _close_handled(db, run, stage_run, open_now)
    if run.interaction_mode != "auto":
        return False  # the researcher decides; the accept closes the signals
    settings = await load_platform_settings(db)
    kinds = sorted({s.kind.value for s in open_now})
    for kind in kinds:
        route = settings.signal_routes.get(kind)
        if route is None or route.stage in {STAY, ""} or route.stage != stage_run.stage_key:
            continue  # an in-stage loop, or a return to another stage, belongs to its own stage
        signals = [s for s in open_now if s.kind.value == kind]
        events = await _loop_events(db, run, kind)
        digests = [e.payload["digest"] for e in events] + [_digest(signals)]
        rounds = sum(1 for e in events if e.payload["action"] == SEND_BACK)
        tokens = await _loop_tokens(db, events)
        gap = None
        if _unchanged_streak(digests) >= settings.loop_no_change_rounds:
            gap = (
                f"The {kind} signal did not change for {settings.loop_no_change_rounds} rounds "
                "in a row; the run goes on with it as an assumption."
            )
        elif rounds >= route.max_rounds:
            gap = (
                f"The {kind} loop reached its limit of {route.max_rounds} rounds; "
                "the run goes on with the signal as an assumption."
            )
        elif tokens >= route.token_cap:
            gap = (
                f"The {kind} loop used {tokens} tokens, its limit is {route.token_cap}; "
                "the run goes on with the signal as an assumption."
            )
        decision = None
        if gap is None:
            try:
                decision = await _send_back(
                    db, app_state, run, stage_run, kind, signals, route.actions, rounds + 1
                )
            except APIError as exc:
                gap = f"The {kind} loop could not go on: {exc.message}"
            except Exception:  # noqa: BLE001 - a loop that breaks must still let the run end
                logger.exception("Sending stage run %s back for %s failed", stage_run.id, kind)
                await db.refresh(run)
                await db.refresh(stage_run)
                gap = (
                    f"The {kind} loop could not go on: the Platform could not send the stage back."
                )
        payload = {
            "kind": kind,
            "action": SEND_BACK if decision is not None else END,
            "round": rounds + 1,
            "digest": digests[-1],
            "signal_ids": [s.id for s in signals],
            "tokens": tokens,
        }
        if decision is not None:
            append_run_event(
                db,
                run,
                stage_run,
                EVENT_LOOP,
                payload | {"decision_id": str(decision.id)},
                actor="system",
            )
            return True
        append_run_event(db, run, stage_run, EVENT_LOOP, payload | {"gap": gap}, actor="system")
        for signal in signals:
            _close(db, run, stage_run, signal, SignalStatus.assumed, gap=gap, tokens=tokens)
    return False


async def _send_back(db, app_state, run, stage_run, kind, signals, actions, round_number):
    from management.research import orchestrator  # noqa: PLC0415 - orchestrator imports this module

    # A savepoint: a send-back that breaks half way leaves nothing behind.
    async with db.begin_nested():
        decision = await orchestrator.send_back(
            db,
            app_state,
            stage_run,
            target_stage_key=stage_run.stage_key,
            note=_note(kind, signals, actions),
            artifact_ids=[],
            actor="system",
            user_id=None,
            reason=(
                f"The {kind} signal is open: the signal table returns the stage "
                f"(round {round_number})."
            ),
            mode="redo",
            start_after=datetime.now(UTC),
        )
    run.status = "running"  # the stage waits for the sweep; the run is not waiting for a person
    return decision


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
