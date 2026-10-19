"""RunManager: owns the runs of one engine process, their runner tasks and the outbox."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from uuid import uuid4

import httpx
from logos_contract import (
    TERMINAL_PHASES,
    EventEnvelope,
    GateAnswer,
    GateKind,
    PauseReason,
    Phase,
    RunCreateRequest,
    RunCreateResponse,
    RunResumeRequest,
    RunState,
)

from ..context import ClientFactory, RunControl, Secrets
from ..publish import PlatformClient
from ..redact import register
from ..runner import Runner, finish, set_phase
from ..spec import EngineSpec
from ..store import RunRecord, RunStore
from .outbox import Outbox
from .settings import Settings

logger = logging.getLogger("logos_engine.manager")
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Error codes of the engine routes (UPPER_SNAKE).
RUN_NOT_FOUND = "RUN_NOT_FOUND"
RUN_CLOSED = "RUN_CLOSED"
RUN_NOT_PAUSED = "RUN_NOT_PAUSED"
GATE_NOT_OPEN = "GATE_NOT_OPEN"
GATE_ACTION_INVALID = "GATE_ACTION_INVALID"
GATE_OPTION_INVALID = "GATE_OPTION_INVALID"
STAGE_KEY_UNSUPPORTED = "STAGE_KEY_UNSUPPORTED"
CREDENTIALS_REQUIRED = "CREDENTIALS_REQUIRED"
INVALID_SETTINGS = "INVALID_SETTINGS"


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class RunHandle:
    store: RunStore
    platform: PlatformClient
    control: RunControl = field(default_factory=RunControl)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    secrets: Secrets | None = None  # in memory only
    task: asyncio.Task[None] | None = None

    @property
    def alive(self) -> bool:
        return self.task is not None and not self.task.done()


class RunManager:
    def __init__(
        self,
        spec: EngineSpec,
        client_factory: ClientFactory,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        delivery_attempts: int = 4,
        settle_seconds: float = 1.0,
    ):
        self.spec = spec
        self.client_factory = client_factory
        self.settings = settings
        self._transport = transport
        self._sleep = sleep
        self._attempts = delivery_attempts
        self._settle_seconds = settle_seconds
        self.runs: dict[str, RunHandle] = {}
        self.by_stage_run: dict[str, str] = {}
        self.outbox = Outbox(self._platform_closed)
        self._create_lock = asyncio.Lock()
        register(settings.service_key.get_secret_value())

    # -- lifecycle ----------------------------------------------------------------------

    async def startup(self) -> None:
        """Index the runs on disk. A run that was running when the process died is paused with
        reason ``interrupted``; the Platform resumes it with keys. Then resume event delivery."""
        self.outbox.attach(asyncio.get_running_loop())
        root = self.settings.runs_root
        root.mkdir(parents=True, exist_ok=True)
        step_keys = [s.key for s in self.spec.steps]
        for path in sorted(p for p in root.iterdir() if (p / "run.json").is_file()):
            try:
                store = RunStore(path, step_keys)
            except (OSError, ValueError):
                logger.error("run directory %s is unreadable; skipped", path.name)
                continue
            handle = self._handle(store)
            record = store.record
            self.runs[record.engine_run_id] = handle
            self.by_stage_run[record.stage_run_id] = record.engine_run_id
            if record.phase not in TERMINAL_PHASES | {Phase.paused, Phase.awaiting_researcher}:
                set_phase(store, Phase.paused, PauseReason.interrupted)
            self.outbox.notify(store, handle.platform)

    async def shutdown(self) -> None:
        """Stop tasks without changing any run: the next startup recovers them."""
        tasks = [h.task for h in self.runs.values() if h.alive]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.outbox.close()
        for handle in self.runs.values():
            await handle.platform.aclose()

    def _handle(self, store: RunStore) -> RunHandle:
        platform = PlatformClient(
            store.request.callback_url,
            self.settings.service_key.get_secret_value(),
            transport=self._transport,
            attempts=self._attempts,
            sleep=self._sleep,
        )
        handle = RunHandle(store=store, platform=platform)
        store.subscribe(lambda _event: self.outbox.notify(store, platform))
        return handle

    async def _platform_closed(self, engine_run_id: str) -> None:
        handle = self.runs.get(engine_run_id)
        if handle is None or handle.store.record.phase in TERMINAL_PHASES:
            return
        logger.warning("Platform closed run %s; cancelling it", engine_run_id)
        await self._cancel(handle)

    # -- create -------------------------------------------------------------------------

    async def create(self, request: RunCreateRequest) -> RunCreateResponse:
        if request.stage_key not in self.spec.stage_keys:
            raise ApiError(422, STAGE_KEY_UNSUPPORTED, f"unknown stage_key {request.stage_key!r}")
        try:
            parsed = self.spec.parse_settings(request.settings)
        except ValueError as exc:
            raise ApiError(422, INVALID_SETTINGS, str(exc)) from None
        # Keep the complete typed values: a resume reads them back, whatever the defaults become.
        request = request.model_copy(update={"settings": parsed.model_dump(mode="json")})
        self.outbox.attach(asyncio.get_running_loop())
        async with self._create_lock:
            known = self.by_stage_run.get(request.stage_run_id)
            if known is not None:
                phase = self.runs[known].store.record.phase
                return RunCreateResponse(engine_run_id=known, phase=phase, created=False)
            run_id = f"run-{uuid4().hex[:16]}"
            record = RunRecord(
                engine_run_id=run_id,
                stage_run_id=request.stage_run_id,
                mode=request.interaction_mode,
            )
            store = RunStore.create(
                self.settings.runs_root, request, record, [s.key for s in self.spec.steps]
            )
            handle = self._handle(store)
            handle.secrets = self._secrets_of(request.models, request.integrations)
            self.runs[run_id] = handle
            self.by_stage_run[request.stage_run_id] = run_id
            store.append_event("run.phase_changed", payload={"from": None}, phase=Phase.drafting)
            self._spawn(handle)
            return RunCreateResponse(engine_run_id=run_id, phase=Phase.drafting, created=True)

    @staticmethod
    def _secrets_of(models, integrations) -> Secrets:
        for role in ("stage", "review"):
            key = getattr(models, role).api_key
            if key is not None:
                register(key.get_secret_value())
        for key in (integrations or {}).values():
            register(key.get_secret_value())
        return Secrets(models=models, integrations=dict(integrations or {}))

    def _spawn(self, handle: RunHandle) -> None:
        if handle.alive:
            return
        assert handle.secrets is not None
        runner = Runner(
            spec=self.spec,
            store=handle.store,
            secrets=handle.secrets,
            client_factory=self.client_factory,
            platform=handle.platform,
            control=handle.control,
            wake=handle.wake,
        )
        handle.task = asyncio.get_running_loop().create_task(runner.run())

    # -- reads --------------------------------------------------------------------------

    def get(self, engine_run_id: str) -> RunHandle:
        handle = self.runs.get(engine_run_id) if RUN_ID.match(engine_run_id) else None
        if handle is None:
            raise ApiError(404, RUN_NOT_FOUND, "no such run")
        return handle

    def state(self, engine_run_id: str) -> RunState:
        store = self.get(engine_run_id).store
        rec = store.record
        return RunState(
            engine_run_id=rec.engine_run_id,
            stage_run_id=rec.stage_run_id,
            phase=rec.phase,
            step_key=rec.step_key,
            waiting_input=rec.phase == Phase.awaiting_researcher and rec.open_gate is not None,
            open_gate=rec.open_gate,
            cost_usd=Decimal("0"),
            last_source_seq=store.last_seq,
            failure=rec.failure,
            pause_reason=rec.pause_reason,
        )

    def events(self, engine_run_id: str, after: int, limit: int) -> list[EventEnvelope]:
        return self.get(engine_run_id).store.events(after, limit)

    def active_runs(self) -> int:
        return sum(1 for h in self.runs.values() if h.store.record.phase not in TERMINAL_PHASES)

    # -- gate answer --------------------------------------------------------------------

    async def answer(self, engine_run_id: str, gate_id: str, answer: GateAnswer) -> RunState:
        handle = self.get(engine_run_id)
        store = handle.store
        record = store.record
        gate = record.open_gate
        if gate is None or gate.gate_id != gate_id:
            raise ApiError(409, GATE_NOT_OPEN, "that gate is not open")
        if gate.kind == GateKind.question:
            if answer.action != "answer":
                raise ApiError(422, GATE_ACTION_INVALID, "a question gate takes action 'answer'")
            if answer.option_id not in {o.option_id for o in gate.options}:
                raise ApiError(422, GATE_OPTION_INVALID, "option_id is not one of the options")
        elif answer.action == "answer":
            raise ApiError(422, GATE_ACTION_INVALID, "a review gate takes 'approve' or 'comment'")
        gate_phase = record.gate_phase or Phase.drafting
        store.update(
            pending_answer=answer,
            pending_gate_key=record.open_gate_key,
            open_gate=None,
            open_gate_key=None,
        )
        store.append_event(
            "run.gate_closed",
            payload={"gate_id": gate_id, "action": answer.action, "actor": answer.actor},
            phase=record.phase,
            step_key=gate.step_key,
        )
        if record.phase == Phase.awaiting_researcher:
            set_phase(store, gate_phase)
            if not handle.alive and handle.secrets is None:
                # The process restarted while the gate was open: no keys to continue with.
                set_phase(store, Phase.paused, PauseReason.interrupted)
        handle.wake.set()
        return self.state(engine_run_id)

    # -- pause, resume, cancel ----------------------------------------------------------

    async def pause(self, engine_run_id: str) -> RunState:
        handle = self.get(engine_run_id)
        phase = handle.store.record.phase
        if phase in TERMINAL_PHASES:
            raise ApiError(409, RUN_CLOSED, "the run has ended")
        if phase != Phase.paused:
            if handle.alive:
                handle.control.request_pause(PauseReason.researcher)
                handle.wake.set()
                await self._settle(handle)
            else:
                set_phase(handle.store, Phase.paused, PauseReason.researcher)
        return self.state(engine_run_id)

    async def resume(self, engine_run_id: str, body: RunResumeRequest | None) -> RunState:
        handle = self.get(engine_run_id)
        store = handle.store
        record = store.record
        if record.phase in TERMINAL_PHASES:
            raise ApiError(409, RUN_CLOSED, "the run has ended")
        if body is not None and body.models is not None:
            handle.secrets = self._secrets_of(body.models, body.integrations)
        elif body is not None and body.integrations is not None and handle.secrets is not None:
            handle.secrets = self._secrets_of(handle.secrets.models, body.integrations)
        if record.phase != Phase.paused:
            if handle.alive:
                return self.state(engine_run_id)  # already running
            raise ApiError(409, RUN_NOT_PAUSED, "the run is not paused")
        if handle.secrets is None:
            raise ApiError(
                409, CREDENTIALS_REQUIRED, "send models and integrations to resume this run"
            )
        if handle.alive:  # a pause still settling: let it finish, then continue
            await self._settle(handle)
        handle.control.clear_pause()
        record = store.record
        if record.open_gate is not None:
            set_phase(store, Phase.awaiting_researcher)
        else:
            step = self.spec.step(record.step_key) if record.step_key else self.spec.steps[0]
            set_phase(store, step.phase)
        self._spawn(handle)
        return self.state(engine_run_id)

    async def cancel(self, engine_run_id: str) -> RunState:
        handle = self.get(engine_run_id)
        phase = handle.store.record.phase
        if phase in TERMINAL_PHASES and phase != Phase.cancelled:
            raise ApiError(409, RUN_CLOSED, "the run has ended")
        await self._cancel(handle)
        return self.state(engine_run_id)

    async def _cancel(self, handle: RunHandle) -> None:
        handle.control.request_cancel()
        handle.wake.set()
        if handle.alive:
            assert handle.task is not None
            handle.task.cancel()
            await self._settle(handle)
        finish(handle.store, Phase.cancelled)

    async def _settle(self, handle: RunHandle) -> None:
        """Give a runner a moment to reach its pause or cancel before answering the request."""
        if handle.task is not None:
            await asyncio.wait({handle.task}, timeout=self._settle_seconds)
