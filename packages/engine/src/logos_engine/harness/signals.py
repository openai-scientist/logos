"""The signal ledger of a stage run: the signals the stage found, kept as the workspace object
``signals`` and copied to the ``signals.json`` step output the stage artifact reads its metadata
from. A signal is one record per kind, stage and refs."""

from typing import Any

from logos_contract.artifacts import (
    SIGNALS_FILE,
    Signal,
    SignalKind,
    SignalRefs,
    SignalStatus,
    signal_id,
)

from .contract import Actor, Workspace

SIGNALS = "signals"


def signals_of(ws: Workspace) -> list[Signal]:
    """Every signal of the run, oldest first."""
    return [Signal.model_validate(item) for item in ws.get(SIGNALS) or []]


def open_signals(ws: Workspace) -> list[Signal]:
    return [s for s in signals_of(ws) if s.status is SignalStatus.open]


def add_signal(ws: Workspace, signal: Signal) -> bool:
    """Append ``signal`` unless the ledger already holds one of the same kind, stage and refs.
    Returns whether it was appended."""
    wanted = signal_id(signal.kind, signal.stage, signal.refs)
    items = signals_of(ws)
    if any(signal_id(s.kind, s.stage, s.refs) == wanted for s in items):
        return False
    dumped: list[dict[str, Any]] = [s.model_dump(mode="json") for s in [*items, signal]]
    _save(ws, dumped)
    return True


def withdraw_signals(ws: Workspace, kind: SignalKind, stage: str) -> None:
    """Take the signals of ``kind`` from ``stage`` out of the ledger: what they said no longer
    holds, and the stage artifact publishes the ledger as it stands."""
    kept = [s.model_dump(mode="json") for s in signals_of(ws) if (s.kind, s.stage) != (kind, stage)]
    if len(kept) != len(ws.get(SIGNALS) or []):
        _save(ws, kept)


def drop_signal(ws: Workspace, kind: SignalKind, stage: str, refs: SignalRefs) -> None:
    """Take the one signal of ``kind``, ``stage`` and ``refs`` out of the ledger, if it holds it."""
    wanted = signal_id(kind, stage, refs)
    kept = [s.model_dump(mode="json") for s in signals_of(ws) if s.id != wanted]
    if len(kept) != len(ws.get(SIGNALS) or []):
        _save(ws, kept)


def _save(ws: Workspace, dumped: list[dict[str, Any]]) -> None:
    ws.put(SIGNALS, dumped, Actor.code)
    ws.ctx.write(SIGNALS_FILE, dumped)
