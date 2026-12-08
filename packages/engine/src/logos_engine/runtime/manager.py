"""RunManager: owns the runs of one engine process, their runner tasks and the outbox."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import logging
import pathlib
import re
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import httpx
from logos_contract import (
    TERMINAL_PHASES,
    EventClass,
    EventEnvelope,
    FailureInfo,
    GateAnswer,
    GateKind,
    PauseReason,
    Phase,
    RunCreateRequest,
    RunCreateResponse,
    RunResumeRequest,
    RunState,
)

from ..context import ClientFactory, RunControl, Secrets, UsageMeter
from ..narrate import narrate
from ..publish import PlatformClient
from ..redact import register
from ..runner import Runner, finish, set_phase
from ..spec import EngineSpec
from ..store import RunRecord, RunStore, open_prior
from .outbox import Outbox
from .settings import Settings

logger = logging.getLogger("logos_engine.manager")
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Error codes of the engine routes (UPPER_SNAKE).
RUN_NOT_FOUND = "RUN_NOT_FOUND"
RUN_CLOSED = "RUN_CLOSED"
RUN_NOT_PAUSED = "RUN_NOT_PAUSED"
RUN_STOPPING = "RUN_STOPPING"  # 503: the old runner has not stopped yet; the Platform retries
RUN_DELETE_FAILED = "RUN_DELETE_FAILED"
GATE_NOT_OPEN = "GATE_NOT_OPEN"
GATE_ACTION_INVALID = "GATE_ACTION_INVALID"
GATE_OPTION_INVALID = "GATE_OPTION_INVALID"
STAGE_KEY_UNSUPPORTED = "STAGE_KEY_UNSUPPORTED"
CREDENTIALS_REQUIRED = "CREDENTIALS_REQUIRED"
INVALID_SETTINGS = "INVALID_SETTINGS"
TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
ENGINE_RESTARTS = "ENGINE_RESTARTS"  # failure code of a run that kept killing the engine
MAX_RESTARTS = 3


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
    #: The run's one meter, kept across pauses and resumes: a model call that a pause cancelled
    #: is charged when its worker thread ends, after the next runner may have started.
    usage: UsageMeter | None = None
    task: asyncio.Task[None] | None = None
    runner: Runner | None = None  # the runner of ``task``

    @property
    def alive(self) -> bool:
        return self.task is not None and not self.task.done()


_SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".json", ".txt", ".j2"}


def code_fingerprint(engine_key: str) -> str:
    """A hash of the code a run of this engine executes: logos_contract, logos_engine and the
    engine's own package (``logos_<engine_key>``), prompts included. Equal code gives an equal
    hash."""
    digest = hashlib.sha256()
    for name in ("logos_contract", "logos_engine", f"logos_{engine_key}"):
        try:
            package = importlib.import_module(name)
        except ImportError:
            continue
        base = pathlib.Path(package.__file__).parent
        for path in sorted(p for p in base.rglob("*") if p.suffix in _SOURCE_SUFFIXES):
            if "__pycache__" in path.parts:
                continue
            digest.update(f"{name}/{path.relative_to(base).as_posix()}\0".encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _asked(request) -> tuple:
    """What a run was asked to do, as far as reuse of its steps cares. Model keys are left out."""
    models = {
        role: (getattr(request.models, role).provider, getattr(request.models, role).model)
        for role in ("stage", "review")
    }
    return (
        request.stage_key,
        request.settings,
        models,
        request.profile,
        request.review_policy,
    )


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
        stop_seconds: float = 10.0,
    ):
        self.spec = spec
        self.client_factory = client_factory
        self.settings = settings
        self.build = code_fingerprint(spec.engine_key)
        self._transport = transport
        self._sleep = sleep
        self._attempts = delivery_attempts
        self._settle_seconds = settle_seconds
        self._stop_seconds = stop_seconds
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
        current = [s.key for s in self.spec.steps]
        for path in sorted(p for p in root.iterdir() if (p / "run.json").is_file()):
            try:
                store = RunStore(path, current)
                if store.record.step_keys is not None:
                    # A run keeps the step list it was made with, so its directories stay found
                    # after a deploy adds or removes a step; new steps follow the recorded ones.
                    recorded = store.record.step_keys
                    store.step_keys = [*recorded, *(k for k in current if k not in recorded)]
            except (OSError, ValueError):
                logger.error("run directory %s is unreadable; skipped", path.name)
                continue
            handle = self._handle(store)
            record = store.record
            self.runs[record.engine_run_id] = handle
            self.by_stage_run[record.stage_run_id] = record.engine_run_id
            clean = record.clean_stop
            if clean:
                store.update(clean_stop=False)
            if record.phase not in TERMINAL_PHASES | {Phase.paused, Phase.awaiting_researcher}:
                restarts = record.restarts if clean else record.restarts + 1
                store.update(restarts=restarts)
                if restarts >= MAX_RESTARTS:
                    finish(
                        store,
                        Phase.failed,
                        FailureInfo(
                            code=ENGINE_RESTARTS,
                            message=f"The engine restarted {MAX_RESTARTS} times during this step, "
                            "most likely out of memory. Rerunning would repeat it: use a smaller "
                            "table or ask for a larger engine.",
                        ),
                    )
                else:
                    set_phase(store, Phase.paused, PauseReason.interrupted)
            self.outbox.notify(store, handle.platform)

    async def shutdown(self) -> None:
        """Stop tasks and mark each stopped run as cleanly stopped: the next startup recovers it
        without counting a restart. A process killed without this call still counts."""
        stopped = [h for h in self.runs.values() if h.alive]
        tasks = [h.task for h in stopped if h.task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for handle in stopped:
            if handle.store.record.phase not in TERMINAL_PHASES:
                handle.store.update(clean_stop=True)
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
            parsed = self.spec.parse_settings(request.settings, request.min_cell)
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
                build=self.build,
            )
            store = RunStore.create(
                self.settings.runs_root, request, record, [s.key for s in self.spec.steps]
            )
            try:
                handle = self._handle(store)
                handle.secrets = self._secrets_of(request.models, request.integrations)
                store.append_event(
                    "run.phase_changed", payload={"from": None}, phase=Phase.drafting
                )
                # The copy runs off the event loop. The run is not listed yet, so no route can
                # touch it half-copied; the lock keeps a second create of the same stage run
                # waiting.
                await self._reuse_prior(store)
            except BaseException:
                # a directory left behind would come back at the next start as a second run of
                # the same stage run, beside the one the Platform's retry makes
                await self.outbox.forget(run_id)
                await asyncio.to_thread(shutil.rmtree, store.path, True)
                raise
            self.runs[run_id] = handle
            self.by_stage_run[request.stage_run_id] = run_id
            self._spawn(handle)
            return RunCreateResponse(engine_run_id=run_id, phase=Phase.drafting, created=True)

    def _prior_store(self, store: RunStore) -> RunStore | None:
        """The run named by ``prior_engine_run_id`` when this run may continue from it: the
        engine opted in, the prior run finished, and it asked the same (stage, inputs, settings,
        models, profile, review policy) with the same code."""
        if not self.spec.reuses_prior_run:
            return None
        prior = open_prior(
            store,
            on_unfinished=lambda run_id: self._not_reused(
                store,
                run_id,
                "prior_running",
                f"Run {run_id} is still running: every step runs again.",
            ),
        )
        if prior is None:
            return None
        prior_id = prior.record.engine_run_id
        new, old = store.request, prior.request
        # A revision of an engine with a revise entry asks for new feedback by definition: the
        # steps before the entry do not read it, so only the other inputs must be equal.
        ignored = {"prior_engine_run_id": None}
        if self._revising(store):
            ignored |= {"feedback": [], "history": [], "revision": False}
        same_inputs = new.inputs.model_copy(update=ignored) == old.inputs.model_copy(update=ignored)
        if _asked(new) != _asked(old) or not same_inputs:
            return None
        if prior.record.build != self.build:
            # A fix to a finished step must run: its old output would hide the fix. A prior run
            # that recorded no build cannot be compared, so its steps are not trusted either.
            reason = "unknown_code" if prior.record.build is None else "code_changed"
            self._not_reused(
                store,
                prior_id,
                reason,
                f"The engine code changed since run {prior_id}: every step runs again."
                if reason == "code_changed"
                else f"Run {prior_id} has no code record: every step runs again.",
            )
            return None
        return prior

    def _not_reused(self, store: RunStore, prior_id: str, reason: str, summary: str) -> None:
        store.append_event(
            f"{self.spec.engine_key}.run_not_reused",
            klass=EventClass.activity,
            payload={"prior_engine_run_id": prior_id, "reason": reason},
            phase=store.record.phase,
            step_key=self.spec.steps[0].key,
            actor=self.spec.engine_key,
            summary=summary,
        )

    def _revising(self, store: RunStore) -> bool:
        return store.request.inputs.revision and self.spec.revise_entry is not None

    async def _reuse_prior(self, store: RunStore) -> None:
        """Adopt finished steps and an opted-in checkpoint when continuing the same pass."""
        prior = self._prior_store(store)
        if prior is None:
            return
        run_id, prior_id = store.record.engine_run_id, prior.record.engine_run_id
        ignored = {"prior_engine_run_id": None}
        same_pass = store.request.inputs.model_copy(
            update=ignored
        ) == prior.request.inputs.model_copy(update=ignored)
        revising = self._revising(store) and not same_pass

        def copy() -> tuple[list[str], str | None]:
            steps = store.adopt_finished_steps(
                prior, stop_at=self.spec.revise_entry if revising else None
            )
            if steps and self.spec.reuse_prior is not None:
                self.spec.reuse_prior(prior.path, store.path, prior_id, run_id)
            checkpoint = None
            if (
                same_pass
                and self.spec.recover_checkpoint is not None
                and len(steps) < len(store.step_keys)
                and store.request.interaction_mode == prior.request.interaction_mode
                and store.request.permission_policy == prior.request.permission_policy
            ):
                key = store.step_keys[len(steps)]
                if (
                    key in prior.step_keys
                    and prior.manifest(key) is None
                    and self.spec.recover_checkpoint(prior, store, key)
                ):
                    checkpoint = key
            return steps, checkpoint

        try:
            steps, checkpoint = await asyncio.to_thread(copy)
        except (OSError, ValueError):
            logger.exception("cannot reuse run %s for %s; starting fresh", prior_id, run_id)
            shutil.rmtree(store.path / "steps", ignore_errors=True)
            return
        if not steps and checkpoint is None:
            return  # nothing adopted: the loop and attempt counts of the prior run do not apply
        if revising:
            # A revision starts a new pass: no loop or attempt count carries over.
            store.update(revision_reused=True)
            count = sum(len(item.findings) for item in store.request.inputs.feedback)
            store.append_event(
                f"{self.spec.engine_key}.run_revising",
                klass=EventClass.activity,
                payload={"prior_engine_run_id": prior_id, "steps": steps, "findings": count},
                phase=store.record.phase,
                step_key=steps[-1],
                actor=self.spec.engine_key,
                summary=narrate(
                    store.request.language,
                    "run_revising",
                    f"Revising from run {prior_id}: reused step(s) "
                    + ", ".join(steps)
                    + f"; {count} finding(s) to address",
                    count=len(steps),
                    findings=count,
                ),
            )
            return
        # Back edges keep counting; usage, artifacts and gaps stay with the prior run.
        store.update(
            loops=dict(prior.record.loops),
            attempt=prior.record.attempt,
            revision_reused=self._revising(store),
        )
        store.append_event(
            f"{self.spec.engine_key}.run_reused",
            klass=EventClass.activity,
            payload={
                "prior_engine_run_id": prior_id,
                "steps": steps,
                **({"checkpoint": checkpoint} if checkpoint else {}),
            },
            phase=store.record.phase,
            step_key=checkpoint or steps[-1],
            actor=self.spec.engine_key,
            summary=narrate(
                store.request.language,
                "run_reused_checkpoint" if checkpoint else "run_reused",
                f"Continuing from run {prior_id}: reused the saved workspace of {checkpoint}."
                if checkpoint
                else f"Continuing from run {prior_id}: reused finished step(s) " + ", ".join(steps),
                count=len(steps),
                step=checkpoint,
            ),
        )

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
        if handle.usage is None:
            handle.usage = UsageMeter(handle.store.record.usage)
        runner = Runner(
            spec=self.spec,
            store=handle.store,
            secrets=handle.secrets,
            client_factory=self.client_factory,
            platform=handle.platform,
            control=handle.control,
            wake=handle.wake,
            usage=handle.usage,
        )
        handle.runner = runner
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
            last_source_seq=store.last_seq,
            failure=rec.failure,
            pause_reason=rec.pause_reason,
        )

    def events(self, engine_run_id: str, after: int, limit: int) -> list[EventEnvelope]:
        return self.get(engine_run_id).store.events(after, limit)

    def tool(self, engine_run_id: str, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """Answers a tool of the engine over the run's files, as its steps read them."""
        fn = self.spec.tools.get(name)
        if fn is None:
            raise ApiError(404, TOOL_NOT_FOUND, f"the engine has no tool {name!r}")
        handle = self.get(engine_run_id)
        secrets = handle.secrets or Secrets(models=handle.store.request.models, integrations={})
        # The run's context as a step gets it, on a meter of its own: a tool's reads are not the
        # run's work, and it is never started.
        runner = Runner(
            spec=self.spec,
            store=handle.store,
            secrets=secrets,
            client_factory=self.client_factory,
            platform=handle.platform,
            control=RunControl(),
            wake=asyncio.Event(),
            usage=UsageMeter(),
        )
        return fn(runner.ctx, body)

    def active_runs(self) -> int:
        return sum(1 for h in self.runs.values() if h.store.record.phase not in TERMINAL_PHASES)

    # -- gate answer --------------------------------------------------------------------

    async def answer(self, engine_run_id: str, gate_id: str, answer: GateAnswer) -> RunState:
        handle = self.get(engine_run_id)
        store = handle.store
        record = store.record
        gate = record.open_gate
        if gate is None or gate.gate_id != gate_id:
            earlier = record.closed_answers.get(gate_id)
            if earlier is None and record.closed_gate_id == gate_id:
                earlier = record.closed_answer
            if earlier == answer:
                return self.state(engine_run_id)  # the same answer again: a retry, not a refusal
            raise ApiError(409, GATE_NOT_OPEN, "that gate is not open")
        if gate.kind == GateKind.question:
            if gate.action in self.spec.researcher_decisions and answer.actor != "user":
                raise ApiError(422, GATE_ACTION_INVALID, "this decision needs the researcher")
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
            closed_gate_id=gate_id,
            closed_answer=answer,
            closed_answers={**record.closed_answers, gate_id: answer},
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
            if not handle.alive:
                if handle.secrets is None:
                    # The process restarted while the gate was open: no keys to continue with.
                    set_phase(store, Phase.paused, PauseReason.interrupted)
                else:
                    self._spawn(handle)  # nothing else would run the answered gate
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
        if record.phase != Phase.paused:
            if handle.alive:
                handle.control.clear_pause()  # a pause request that has not landed yet
                return self.state(engine_run_id)  # already running
            raise ApiError(409, RUN_NOT_PAUSED, "the run is not paused")
        if body is not None and body.models is not None:
            handle.secrets = self._secrets_of(body.models, body.integrations)
        elif body is not None and body.integrations is not None and handle.secrets is not None:
            handle.secrets = self._secrets_of(handle.secrets.models, body.integrations)
        if handle.secrets is None:
            raise ApiError(
                409, CREDENTIALS_REQUIRED, "send models and integrations to resume this run"
            )
        if handle.alive:  # a pause still settling: stop it for good before a new runner starts
            assert handle.task is not None
            handle.task.cancel()
            await asyncio.wait({handle.task}, timeout=self._stop_seconds)
            if handle.alive:
                raise ApiError(503, RUN_STOPPING, "the run is still stopping; retry the resume")
            if store.record.phase != Phase.paused:  # another request moved the run meanwhile
                return self.state(engine_run_id)
        handle.control.clear_pause()
        record = store.record
        if body is not None and body.token_budget is not None:
            # A raised budget is what the run has left now; what this stage already used is kept.
            used = sum(
                c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in record.usage.values()
            )
            record = store.update(token_limit=used + body.token_budget)
        if record.open_gate is not None:
            set_phase(store, Phase.awaiting_researcher)
        else:
            step = self.spec.step(record.step_key) if record.step_key else self.spec.steps[0]
            set_phase(store, step.phase)
        self._spawn(handle)
        return self.state(engine_run_id)

    async def finish(self, engine_run_id: str, gap: str) -> RunState:
        """Ask the stage to end on the best output it has, with ``gap`` in its gaps. The request
        is stored, so a restart keeps it, and a second call changes nothing. A paused run is
        resumed so that it reaches the end; one with no keys waits for the Platform's resume."""
        handle = self.get(engine_run_id)
        store = handle.store
        if store.record.phase in TERMINAL_PHASES:
            raise ApiError(409, RUN_CLOSED, "the run has ended")
        if store.record.finish_gap is None:
            store.update(finish_gap=gap)
        if handle.alive and handle.runner is not None:
            handle.runner.budget.close()
        handle.wake.set()
        if store.record.phase == Phase.awaiting_researcher and not handle.alive:
            # a restart left the gate with no runner to read the request: pause, so the
            # resume below or the Platform's resume runs the stage to its end
            set_phase(store, Phase.paused, PauseReason.interrupted)
        if store.record.phase == Phase.paused and handle.secrets is not None:
            return await self.resume(engine_run_id, None)
        return self.state(engine_run_id)

    async def cancel(self, engine_run_id: str) -> RunState:
        handle = self.get(engine_run_id)
        phase = handle.store.record.phase
        if phase in TERMINAL_PHASES and phase != Phase.cancelled:
            raise ApiError(409, RUN_CLOSED, "the run has ended")
        await self._cancel(handle)
        return self.state(engine_run_id)

    async def delete(self, engine_run_id: str) -> RunState:
        """Remove the run and its directory for good, and answer with its last state. A live run
        is cancelled first. Later calls about the run answer 404."""
        handle = self.get(engine_run_id)
        store = handle.store
        if store.record.phase not in TERMINAL_PHASES:
            await self._cancel(handle)
        elif handle.alive:
            assert handle.task is not None
            handle.task.cancel()
            await self._settle(handle)
        if handle.alive:
            raise ApiError(503, RUN_STOPPING, "the run is still stopping; retry the delete")
        last = self.state(engine_run_id)
        await self.outbox.forget(engine_run_id)
        self.runs.pop(engine_run_id, None)
        self.by_stage_run.pop(store.record.stage_run_id, None)
        try:
            await asyncio.to_thread(shutil.rmtree, store.path)
        except FileNotFoundError:
            pass
        except OSError:
            self.runs[engine_run_id] = handle
            self.by_stage_run[store.record.stage_run_id] = engine_run_id
            self.outbox.remember(store, handle.platform)
            logger.exception("cannot delete run %s", engine_run_id)
            raise ApiError(500, RUN_DELETE_FAILED, "the run directory is not removed") from None
        await handle.platform.aclose()
        return last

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
