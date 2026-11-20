"""The one place the Platform talks to an engine (the Core gateway).

Every command to an engine (create, answer a gate, pause, resume, finish, cancel, delete) and
every query (capabilities, run state, events) goes through a function here. Each command is
recorded as an `EngineCommand` before it is sent and settled when the engine answers:
`applied`, `rejected` with the engine's code, or `unknown` when the answer was lost. A command
sent again keeps its id. Callers keep their own transactions and commit what they decided
before they call, because an engine calls back while it works.
"""

import hashlib
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_contract import (
    Capabilities,
    EventPage,
    GateAnswer,
    RunCreateRequest,
    RunCreateResponse,
    RunResumeRequest,
    RunState,
)

from management.research.engines.client import (
    EngineContractMismatch,
    EngineRejected,
    EngineUnavailable,
)
from management.research.model_gateway import cancel_calls
from management.research.models import EngineCommand


def _client(app_state, engine_key: str):
    return app_state.engines.get(engine_key)


def _digest(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


async def _settle(app_state, command_id: str, state: str, code: str | None = None) -> None:
    async with app_state.session_factory() as db:
        row = await db.get(EngineCommand, command_id)
        if row is not None:
            row.state, row.outcome_code = state, code
            row.settled_at = datetime.now(UTC) if state != "unknown" else None
            await db.commit()


async def _command[T](
    app_state,
    *,
    command_id: str,
    kind: str,
    engine_key: str,
    payload: Any,
    send: Callable[[], Awaitable[T]],
    stage_run_id: UUID | str | None = None,
    engine_run_id: str | None = None,
) -> T:
    now = datetime.now(UTC)
    async with app_state.session_factory() as db:
        row = await db.get(EngineCommand, command_id)
        if row is None:
            row = EngineCommand(
                id=command_id,
                kind=kind,
                engine_key=engine_key,
                stage_run_id=UUID(str(stage_run_id)) if stage_run_id else None,
                engine_run_id=engine_run_id,
                payload_sha256=_digest(payload),
                first_sent_at=now,
            )
            db.add(row)
        row.attempts = (row.attempts or 0) + 1
        row.state, row.last_sent_at = "sent", now
        await db.commit()
    try:
        result = await send()
    except EngineUnavailable:
        await _settle(app_state, command_id, "unknown")
        raise
    except EngineRejected as exc:
        await _settle(app_state, command_id, "rejected", exc.code)
        raise
    except EngineContractMismatch:
        await _settle(app_state, command_id, "rejected", "ENGINE_CONTRACT_MISMATCH")
        raise
    except BaseException:
        await _settle(app_state, command_id, "unknown")
        raise
    await _settle(app_state, command_id, "applied")
    return result


async def command_attempts(db, command_id: str) -> int:
    """How many times a command was sent; 0 when it never was."""
    row = await db.get(EngineCommand, command_id)
    return row.attempts if row is not None else 0


# --- queries ---------------------------------------------------------------------------------


async def capabilities(app_state, engine_key: str) -> Capabilities:
    return await _client(app_state, engine_key).capabilities()


async def get_run(app_state, engine_key: str, engine_run_id: str) -> RunState:
    return await _client(app_state, engine_key).get_run(engine_run_id)


async def events(
    app_state, engine_key: str, engine_run_id: str, *, after: int, limit: int
) -> EventPage:
    return await _client(app_state, engine_key).events(engine_run_id, after=after, limit=limit)


# --- commands --------------------------------------------------------------------------------


async def create_run(app_state, engine_key: str, req: RunCreateRequest) -> RunCreateResponse:
    """The command id is the stage run id: the engine dedupes on it, so a resend is safe."""
    return await _command(
        app_state,
        command_id=req.stage_run_id,
        kind="create",
        engine_key=engine_key,
        stage_run_id=req.stage_run_id,
        payload=req.model_dump(mode="json", exclude={"models", "token_budget"}),
        send=lambda: _client(app_state, engine_key).create_run(req),
    )


async def answer_gate(
    app_state,
    engine_key: str,
    engine_run_id: str,
    gate_id: str,
    answer: GateAnswer,
    *,
    stage_run_id: UUID,
) -> RunState:
    """One command per gate of a stage run: answering again resends the same command."""
    return await _command(
        app_state,
        command_id=f"answer:{stage_run_id}:{gate_id}",
        kind="answer",
        engine_key=engine_key,
        stage_run_id=stage_run_id,
        engine_run_id=engine_run_id,
        payload=answer.model_dump(mode="json"),
        send=lambda: _client(app_state, engine_key).answer_gate(engine_run_id, gate_id, answer),
    )


async def pause(app_state, engine_key: str, engine_run_id: str) -> RunState:
    cancel_calls(app_state, engine_run_id)  # no model answer outlives the order
    return await _command(
        app_state,
        command_id=f"pause:{uuid4()}",
        kind="pause",
        engine_key=engine_key,
        engine_run_id=engine_run_id,
        payload={},
        send=lambda: _client(app_state, engine_key).pause(engine_run_id),
    )


async def resume(
    app_state, engine_key: str, engine_run_id: str, req: RunResumeRequest | None = None
) -> RunState:
    return await _command(
        app_state,
        command_id=f"resume:{uuid4()}",
        kind="resume",
        engine_key=engine_key,
        engine_run_id=engine_run_id,
        payload=req.model_dump(mode="json", exclude={"models"}) if req else {},
        send=lambda: _client(app_state, engine_key).resume(engine_run_id, req),
    )


async def finish(app_state, engine_key: str, engine_run_id: str, gap: str) -> RunState:
    cancel_calls(app_state, engine_run_id)  # no model answer outlives the order
    return await _command(
        app_state,
        command_id=f"finish:{engine_key}:{engine_run_id}",
        kind="finish",
        engine_key=engine_key,
        engine_run_id=engine_run_id,
        payload={"gap": gap},
        send=lambda: _client(app_state, engine_key).finish(engine_run_id, gap),
    )


async def cancel(app_state, engine_key: str, engine_run_id: str) -> RunState:
    cancel_calls(app_state, engine_run_id)  # no model answer outlives the order
    return await _command(
        app_state,
        command_id=f"cancel:{engine_key}:{engine_run_id}",
        kind="cancel",
        engine_key=engine_key,
        engine_run_id=engine_run_id,
        payload={},
        send=lambda: _client(app_state, engine_key).cancel(engine_run_id),
    )


async def delete_run(app_state, engine_key: str, engine_run_id: str) -> RunState:
    cancel_calls(app_state, engine_run_id)  # no model answer outlives the order
    return await _command(
        app_state,
        command_id=f"delete:{engine_key}:{engine_run_id}",
        kind="delete",
        engine_key=engine_key,
        engine_run_id=engine_run_id,
        payload={},
        send=lambda: _client(app_state, engine_key).delete_run(engine_run_id),
    )
