"""The one place the Platform talks to an engine (the Core gateway).

Every command to an engine (create, answer a gate, pause, resume, finish, cancel, delete) and
every query (capabilities, run state, events) goes through a function here, so how commands
are identified, recorded and reconciled is decided in one module. Callers keep their own
transactions: they commit what they decided before they call, because an engine calls back
while it works.
"""

from logos_contract import (
    Capabilities,
    EventPage,
    GateAnswer,
    RunCreateRequest,
    RunCreateResponse,
    RunResumeRequest,
    RunState,
)


def _client(app_state, engine_key: str):
    return app_state.engines.get(engine_key)


async def capabilities(app_state, engine_key: str) -> Capabilities:
    return await _client(app_state, engine_key).capabilities()


async def create_run(app_state, engine_key: str, req: RunCreateRequest) -> RunCreateResponse:
    return await _client(app_state, engine_key).create_run(req)


async def get_run(app_state, engine_key: str, engine_run_id: str) -> RunState:
    return await _client(app_state, engine_key).get_run(engine_run_id)


async def events(
    app_state, engine_key: str, engine_run_id: str, *, after: int, limit: int
) -> EventPage:
    return await _client(app_state, engine_key).events(engine_run_id, after=after, limit=limit)


async def answer_gate(
    app_state, engine_key: str, engine_run_id: str, gate_id: str, answer: GateAnswer
) -> RunState:
    return await _client(app_state, engine_key).answer_gate(engine_run_id, gate_id, answer)


async def pause(app_state, engine_key: str, engine_run_id: str) -> RunState:
    return await _client(app_state, engine_key).pause(engine_run_id)


async def resume(
    app_state, engine_key: str, engine_run_id: str, req: RunResumeRequest | None = None
) -> RunState:
    return await _client(app_state, engine_key).resume(engine_run_id, req)


async def finish(app_state, engine_key: str, engine_run_id: str, gap: str) -> RunState:
    return await _client(app_state, engine_key).finish(engine_run_id, gap)


async def cancel(app_state, engine_key: str, engine_run_id: str) -> RunState:
    return await _client(app_state, engine_key).cancel(engine_run_id)


async def delete_run(app_state, engine_key: str, engine_run_id: str) -> RunState:
    return await _client(app_state, engine_key).delete_run(engine_run_id)
