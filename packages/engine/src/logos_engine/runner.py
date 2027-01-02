"""The run loop: one skeleton for every engine.

Walks the steps of an EngineSpec, skips steps whose manifest is still valid, follows declared
edges, bounds revision loops, opens gates by mode (auto opens none, light at most two per run),
records assumptions, and ends in ``published``, ``failed``, ``cancelled`` or ``paused``.
A limit never stops a run: it ends it early with ``review_complete=false`` and the gaps listed.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import time
import traceback
from typing import Any

from logos_contract import (
    FAILURE_STAGE_TIME_LIMIT,
    TERMINAL_PHASES,
    ArtifactMeta,
    EventClass,
    FailureInfo,
    Gate,
    GateAnswer,
    GateKind,
    GateOption,
    ModelRole,
    PauseReason,
    Phase,
    RunPublished,
    RunUsage,
    TokenUsage,
)
from logos_contract.artifacts import SIGNALS_FILE, STATED_LIMITS_FILE
from logos_contract.disclosure import disclose

from .budget import BudgetExhausted, StageCapReached, TokenBudget
from .context import (
    AskOption,
    ClientFactory,
    InputFile,
    Limits,
    RunCancelled,
    RunContext,
    RunControl,
    RunInterrupted,
    RunPaused,
    Secrets,
    StepError,
    UsageMeter,
)
from .harness.timing import emit_span
from .i18n import REWRITING_ENGINES, presenter_for
from .narrate import narrate
from .provider import ServiceUnavailable
from .publish import PlatformClient, PlatformClosed, PlatformError, media_type
from .redact import scrub
from .spec import MIN_CELL_FIELDS, EngineSpec, GateSpec, Step, StepResult
from .store import RunStore, StepManifest, now, sha256, write_atomic

logger = logging.getLogger("logos_engine.runner")

# Waits before each provider pause, seconds. The Platform resumes an interrupted run at once, so
# the engine waits first: about 25 minutes plus the client's retries ride out a long outage (an
# `ag/` backend once returned 503 for 30+ minutes). The pause after the last wait fails the run.
PROVIDER_WAITS: tuple[float, ...] = (30, 60, 120, 240, 480, 600)
# When the provider says when it opens again (a usage limit that resets), the engine waits until
# then, plus a margin, and the wait is no failed try: a run on 24 December 2026 guessed seven
# times inside one closed hour, failed, and began again from its first step.
REOPEN_MARGIN = 15.0
MAX_NAMED_WAIT = 12 * 3600.0  # of such waits on one step; past it the ordinary count applies
ASK_GATE_KEY = "ask_user"  # the question gate a step opens with ``ctx.ask``
USAGE_REPORT_TOKENS = 10_000  # a run.cost event at least this often within a step
MAX_PROVIDER_PAUSES = len(PROVIDER_WAITS) + 1  # consecutive provider pauses before the run fails


def _budget_cause(exc: BaseException) -> BudgetExhausted | StageCapReached | None:
    """The budget error that is ``exc`` or sits in its cause/context chain."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, BudgetExhausted | StageCapReached):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def _provider_cause(exc: BaseException) -> ServiceUnavailable | None:
    """The ServiceUnavailable (a model provider or another outside service) that is ``exc`` or
    sits in its cause/context chain."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, ServiceUnavailable):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


# -- phase changes, shared with the runtime when no runner is alive -------------------------


def set_phase(store: RunStore, phase: Phase, reason: PauseReason | None = None) -> None:
    """Move to a non-terminal phase and emit run.phase_changed (once per real change)."""
    record = store.record
    if record.phase in TERMINAL_PHASES:
        return
    new_reason = reason if phase == Phase.paused else None
    if record.phase == phase and record.pause_reason == new_reason:
        return
    store.update(phase=phase, pause_reason=new_reason)
    payload: dict[str, Any] = {"from": record.phase.value}
    if new_reason is not None:
        payload["reason"] = new_reason.value
    store.append_event("run.phase_changed", payload=payload, phase=phase, step_key=record.step_key)


def finish(store: RunStore, phase: Phase, failure: FailureInfo | None = None) -> None:
    """End the run. A terminal phase travels only in its own event."""
    record = store.record
    if record.phase in TERMINAL_PHASES:
        return
    store.update(
        phase=phase, failure=failure, pause_reason=None, open_gate=None, open_gate_key=None
    )
    event = {
        Phase.failed: "run.failed",
        Phase.cancelled: "run.cancelled",
    }[phase]
    payload = failure.model_dump(mode="json") if failure else {}
    store.append_event(event, payload=payload, phase=phase, step_key=record.step_key)


class Runner:
    def __init__(
        self,
        *,
        spec: EngineSpec,
        store: RunStore,
        secrets: Secrets,
        client_factory: ClientFactory,
        platform: PlatformClient,
        control: RunControl,
        wake: asyncio.Event,
        usage: UsageMeter | None = None,
    ):
        self.spec = spec
        self.store = store
        self.platform = platform
        self.control = control
        self.wake = wake
        self._primary = spec.primary_artifact  # the run's own, once its settings end it early
        #: When the run began to drive its steps; cleared once the stage start is spanned.
        self._began: float | None = None
        request = store.request
        settings = spec.parse_settings(request.settings, request.min_cell)
        self.usage = usage if usage is not None else UsageMeter(store.record.usage)
        # The stage root: the smaller of the stage cap and the run's tokens for this stage run.
        # Tokens the stage already spent (a resume) count once, from the persisted usage.
        run_tokens = store.record.token_limit or request.token_budget
        self.budget = TokenBudget.stage_root(settings.stage_max_tokens, run_tokens)
        self.budget.charge(self.usage.total)
        if store.record.finish_gap is not None:
            self.budget.close()  # a restart keeps the Platform's request to end the stage
        # Report usage every USAGE_REPORT_TOKENS too, not only at step ends: the Platform pauses
        # the run when its total (stages and PI together) passes the run budget.
        self._reported = self.usage.total
        self.usage.on_add = self._report_usage
        self.usage.budget = self.budget
        self._inputs_dir = store.path / "inputs"
        inputs = [
            InputFile(ref, self._inputs_dir / _file_name(ref.artifact_id))
            for ref in request.inputs.artifacts
        ]
        history = [
            InputFile(ref, self._inputs_dir / "history" / _file_name(ref.artifact_id))
            for ref in request.inputs.history
        ]
        self.ctx = RunContext(
            engine_key=spec.engine_key,
            store=store,
            request=request,
            secrets=secrets,
            client_factory=client_factory,
            control=control,
            usage=self.usage,
            budget=self.budget,
            settings=settings,
            limits=Limits(max_auto_revisions=request.review_policy.max_auto_revisions),
            inputs=inputs,
            history=history,
            max_loops=dict(spec.max_loops),
            researcher_decisions=spec.researcher_decisions,
        )
        self.ctx.bind_presenter(
            presenter_for(
                request.language, spec.rewrites_gates or spec.engine_key in REWRITING_ENGINES
            )
        )

    # -- entry --------------------------------------------------------------------------

    async def run(self) -> None:
        """Drive the run until it ends or stops. Never raises except for task cancellation."""
        try:
            await self._drive()
        except RunPaused as exc:
            self._flush_usage()
            set_phase(self.store, Phase.paused, exc.reason)
        except BudgetExhausted:
            self._flush_usage()
            set_phase(self.store, Phase.paused, PauseReason.budget)
        except RunCancelled:
            self._end(Phase.cancelled)
        except asyncio.CancelledError:
            if self.control.cancelled:
                self._end(Phase.cancelled)
                return
            self._flush_usage()  # the tokens spent so far count against the budget on restart
            raise  # the process is stopping: leave the run as it is, recovery handles it
        except ServiceUnavailable as exc:
            await self._provider_pause(exc)
        except PlatformClosed:
            self._end(Phase.cancelled)
        except PlatformError as exc:
            self._end(Phase.failed, "PLATFORM_ERROR", str(exc))
        except StepError as exc:
            self._end(Phase.failed, exc.code, str(exc))
        except Exception as exc:  # noqa: BLE001 - the run must end in a recorded phase
            logger.exception("run %s crashed", self.store.record.engine_run_id)
            self._end(Phase.failed, "ENGINE_ERROR", f"{type(exc).__name__}: {exc}")

    async def _provider_pause(self, exc: ServiceUnavailable) -> None:
        """The provider stayed down past the client's retries: pause so the Platform resumes the
        run, or fail it after MAX_PROVIDER_PAUSES in a row on this step. A provider that said when
        it opens again (``exc.opens_in``) is waited for until then, outside that count."""
        store = self.store
        opens_in = getattr(exc, "opens_in", None)
        waited = store.record.provider_waited + (opens_in or 0.0)
        named = opens_in is not None and waited <= MAX_NAMED_WAIT
        pauses = store.record.provider_pauses + (0 if named else 1)
        if pauses >= MAX_PROVIDER_PAUSES:
            store.update(provider_pauses=pauses)
            self._end(
                Phase.failed,
                "PROVIDER_UNAVAILABLE",
                f"a service was unavailable {pauses} times in a row: {exc}",
            )
            return
        self._flush_usage()
        step_key = store.record.step_key
        rerun_from = getattr(exc, "rerun_from", None)
        if rerun_from and not self._rerun_target_ok(rerun_from, step_key):
            logger.warning(
                "ignoring rerun_from=%r: not a step at or before %r", rerun_from, step_key
            )
            rerun_from = None
        # An earlier step that fails while it reruns for a later one keeps the later one as the
        # step whose completion resets the counter.
        paused_step = store.record.provider_step
        if (
            pauses > 1
            and paused_step
            and step_key
            and self.spec.index(paused_step) > self.spec.index(step_key)
        ):
            step_key_for_reset = paused_step
        else:
            step_key_for_reset = step_key
        store.update(
            provider_pauses=pauses,
            provider_step=step_key_for_reset,
            provider_waited=waited if named else store.record.provider_waited,
        )
        if rerun_from and step_key:
            steps = self.spec.steps[self.spec.index(rerun_from) : self.spec.index(step_key) + 1]
            record = store.record
            store.archive([s.key for s in steps], record.attempt)
            store.update(attempt=record.attempt + 1)  # the next pause archives apart
        payload = {"step": step_key, "pauses": pauses, "rerun_from": rerun_from}
        if named:
            wait = opens_in + REOPEN_MARGIN
            minutes = max(1, math.ceil(wait / 60))
            payload["opens_in"] = opens_in
            summary = narrate(
                store.request.language,
                "provider_reopens",
                f"The service opens again in about {minutes} min; the run waits, then resumes",
                minutes=minutes,
            )
        else:
            wait = PROVIDER_WAITS[min(pauses, len(PROVIDER_WAITS)) - 1]
            summary = narrate(
                store.request.language,
                "provider_unavailable",
                f"Service unavailable ({scrub(str(exc))[:120]}); waiting {wait:.0f} s, then the "
                f"run resumes ({pauses}/{MAX_PROVIDER_PAUSES})",
                wait=f"{wait:.0f}",
                pauses=pauses,
                limit=MAX_PROVIDER_PAUSES,
            )
        store.append_event(
            f"{self.spec.engine_key}.provider_unavailable",
            klass=EventClass.activity,
            payload=payload,
            phase=store.record.phase,
            step_key=step_key,
            actor=self.spec.engine_key,
            summary=summary,
        )
        if not await self._wait(wait):
            return
        set_phase(store, Phase.paused, PauseReason.interrupted)

    def _rerun_target_ok(self, rerun_from: str, step_key: str | None) -> bool:
        try:
            return step_key is not None and self.spec.index(rerun_from) <= self.spec.index(step_key)
        except (KeyError, ValueError):
            return False

    async def _wait(self, seconds: float) -> bool:
        """Sleep, checking for a pause or cancel each second. False when one came (handled)."""
        loop = asyncio.get_running_loop()
        end = loop.time() + seconds
        while True:
            try:
                self.control.check()
            except RunPaused as exc:
                set_phase(self.store, Phase.paused, exc.reason)
                return False
            except RunCancelled:
                self._end(Phase.cancelled)
                return False
            left = end - loop.time()
            if left <= 0:
                return True
            await asyncio.sleep(min(1.0, left))

    def _end(self, phase: Phase, code: str | None = None, message: str = "") -> None:
        self._flush_usage()
        failure = FailureInfo(code=code, message=scrub(message)[:500]) if code else None
        finish(self.store, phase, failure)

    # -- the walk -----------------------------------------------------------------------

    async def _drive(self) -> None:
        store, spec = self.store, self.spec
        self._began = time.monotonic()
        self.control.check()
        self.ctx.bind_uploader(
            self._upload_for_step, asyncio.get_running_loop(), self._deliver_during_step
        )
        self.ctx.bind_platform(self.platform)
        self.ctx.bind_asker(self._ask, self._close_ask)
        await self._fetch_inputs()
        end = self._early_end()
        primary = end[1] if end is not None else spec.primary_artifact
        self._primary = primary
        key: str | None = spec.steps[0].key
        while key is not None:
            self.control.check()
            step = spec.step(key)
            manifest = store.valid(key)
            where = "before"
            try:
                if manifest is None:
                    self.budget.ensure_open()
                    where = "during"
                    manifest = await self._run_step(step)
                else:
                    await self._replay(step)
                await self._deliver_step(step, manifest, primary)
                if store.record.finish_gap is not None:
                    self.budget.ensure_open()  # no gate opens once the stage is asked to end
                where = "in a gate after"
                override = await self._gates(step, manifest)
            except (StageCapReached, ServiceUnavailable) as exc:
                finish_gap = store.record.finish_gap
                if isinstance(exc, ServiceUnavailable) and finish_gap is None:
                    raise  # an outage the run waits out: a pause, resumed by the Platform
                # A stage asked to end has no time to wait for a service: a call that fails after
                # the request is the end of its time, so the run ends on what it has and says so.
                self._flush_usage()
                self._limit(
                    finish_gap
                    if finish_gap is not None
                    else f"token cap {self.budget.limit} reached {where} step {key}"
                )
                break
            key = self._advance(step, manifest, override)
            if (
                end is not None
                and step.key == end[0]
                and (key is None or spec.index(key) > spec.index(step.key))
            ):
                break
        await self._publish(primary)

    def _early_end(self) -> tuple[str, str] | None:
        """The step this run ends after and the output it then publishes, when its settings
        end it early."""
        if self.spec.early_end is None:
            return None
        end = self.spec.early_end(self.ctx)
        if end is None:
            return None
        step_key, primary = end
        if step_key not in [s.key for s in self.spec.steps]:
            raise StepError("EARLY_END_INVALID", f"the run cannot end after {step_key!r}")
        if primary not in self.spec.output_schemas:
            raise StepError("EARLY_END_INVALID", f"{primary!r} is not an output of the engine")
        return end

    async def _replay(self, step: Step) -> None:
        """A skipped step's content events, so a viewer of this run sees what it holds."""
        if self.spec.replay is None:
            return
        try:
            await self.spec.replay(self.ctx, step.key)
        except RunInterrupted:
            raise
        except Exception:  # noqa: BLE001 - content never fails the run
            logger.exception("replay of step %s failed", step.key)

    def _limit(self, gap: str) -> None:
        self.store.update(incomplete=True)
        self._add_gaps([gap])

    def _add_gaps(self, gaps: list[str]) -> None:
        known = self.store.record.gaps
        new = [g for g in gaps if g not in known]
        if new:
            self.store.update(gaps=[*known, *new])

    def _advance(self, step: Step, manifest: StepManifest, override: str | None) -> str | None:
        """The next step key. A back edge archives the steps it sends back and starts a new
        attempt; an exhausted one continues forward."""
        spec, store = self.spec, self.store
        index = spec.index(step.key)
        default = spec.steps[index + 1].key if index + 1 < len(spec.steps) else None
        chosen = override or manifest.next
        if chosen is None:
            return default
        self._check_edge(step.key, chosen)
        if spec.index(chosen) > index:
            return chosen
        record = store.record
        loop_key = f"{step.key}->{chosen}"
        used, allowed = record.loops.get(loop_key, 0), spec.max_loops[(step.key, chosen)]
        if used >= allowed:
            self._limit(
                f"revision loop {loop_key} used all {allowed} pass(es); "
                "continuing with the current result"
            )
            return default
        affected = [s.key for s in spec.steps[spec.index(chosen) : index + 1]]
        store.archive(affected, record.attempt)
        store.update(loops={**record.loops, loop_key: used + 1}, attempt=record.attempt + 1)
        return chosen

    def _check_edge(self, source: str, target: str) -> None:
        if target not in self.spec.edges.get(source, ()):
            raise StepError(
                "INVALID_EDGE", f"step {source!r} chose {target!r}, which is not declared"
            )

    # -- one step -----------------------------------------------------------------------

    async def _run_step(self, step: Step) -> StepManifest:
        store, ctx = self.store, self.ctx
        set_phase(store, step.phase)
        previous = store.record.step_key
        if previous != step.key:
            store.update(step_key=step.key)
            store.append_event(
                "run.step_changed",
                payload={"from": previous},
                phase=step.phase,
                step_key=step.key,
                summary=narrate(ctx, f"step.{step.key}", "") or None,
            )
        ctx.begin(step.key)
        if self._began is not None:
            # the time from the start of the run to its first step: the inputs fetched and checked
            emit_span(ctx, "start", "stage_start", round((time.monotonic() - self._began) * 1000))
            self._began = None
        result = None
        for attempt in (1, 2):
            try:
                result = await self._call(step.run, ctx)
                break
            except RunInterrupted:
                raise
            except Exception as exc:  # noqa: BLE001 - reported as the step's failure
                spent = _budget_cause(exc)
                if spent is not None:
                    if spent is exc:
                        raise
                    raise spent from exc
                unavailable = _provider_cause(exc)
                if unavailable is not None:
                    if unavailable is exc:
                        raise
                    raise unavailable from exc
                if step.retryable and attempt == 1:
                    logger.warning("step %s failed once, retrying: %s", step.key, scrub(str(exc)))
                    ctx.emit(
                        f"{self.spec.engine_key}.step_retry",
                        {"error": type(exc).__name__},
                        summary=narrate(
                            ctx, "step_retry", f"Step {step.key} failed, retrying once"
                        ),
                    )
                    ctx.begin(step.key)
                    continue
                code = getattr(exc, "code", "STEP_FAILED")
                if not hasattr(exc, "code"):
                    # an error nobody foresaw: the log keeps where it was raised (files, lines
                    # and functions, no value), else a failed run cannot be traced
                    logger.error(
                        "step %s failed with %s at:\n%s",
                        step.key,
                        type(exc).__name__,
                        "".join(traceback.format_tb(exc.__traceback__)),
                    )
                raise StepError(
                    code, f"step {step.key} failed: {type(exc).__name__}: {exc}"
                ) from exc
        if not isinstance(result, StepResult):
            raise StepError("STEP_RESULT_INVALID", f"step {step.key} did not return a StepResult")
        if result.next is not None:
            self._check_edge(step.key, result.next)
        outputs = dict(ctx.written)
        try:
            for name, value in result.outputs.items():
                outputs[name] = store.write_output(step.key, name, value)
        except (TypeError, ValueError) as exc:
            raise StepError("STEP_OUTPUT_INVALID", f"step {step.key}: {exc}") from exc
        manifest = StepManifest(
            step=step.key,
            attempt=store.record.attempt,
            inputs=dict(ctx.dependencies),
            outputs=outputs,
            next=result.next,
            review_complete=result.review_complete,
            gaps=list(result.gaps),
        )
        self._flush_usage()
        store.write_manifest(manifest)
        record = store.record
        if (record.provider_pauses or record.provider_waited) and record.provider_step in (
            None,
            step.key,
        ):
            store.update(provider_pauses=0, provider_step=None, provider_waited=0.0)
        self._add_gaps(result.gaps)
        return manifest

    @staticmethod
    async def _call(fn: Any, *args: Any) -> Any:
        if inspect.iscoroutinefunction(fn):
            return await fn(*args)
        result = await asyncio.to_thread(fn, *args)
        return await result if inspect.isawaitable(result) else result

    def _report_usage(self) -> None:
        if self.usage.total - self._reported >= USAGE_REPORT_TOKENS:
            self._reported = self.usage.total
            self._flush_usage()

    def _flush_usage(self) -> None:
        """Persist token counts and tell the Platform."""
        snapshot = self.usage.snapshot()
        if snapshot == self.store.record.usage or self.store.record.phase in TERMINAL_PHASES:
            return
        self.store.update(usage=snapshot)
        usage = RunUsage(
            usage={ModelRole(role): TokenUsage(**counts) for role, counts in snapshot.items()}
        )
        self.store.append_event(
            "run.cost", payload=usage.model_dump(mode="json"), phase=self.store.record.phase
        )

    # -- gates --------------------------------------------------------------------------

    async def _gates(self, step: Step, manifest: StepManifest) -> str | None:
        """Open the gates declared after ``step`` for this mode. Returns a step key chosen by a
        gate (or recorded from an earlier pass), else None."""
        store = self.store
        mode = store.record.mode
        if self._takes_back_edge(step, manifest):
            return None  # the step will run again: no gate on a pass that is revised
        gates = [
            g
            for g in self.spec.gates_after(step.key)
            if mode in g.modes and (g.when is None or g.when(self.ctx))
        ]
        chosen: str | None = None
        for gate in gates:
            if gate.key in manifest.gates:
                chosen = manifest.gates[gate.key].get("next") or chosen
                continue
            answer_next = await self._run_gate(step, gate)
            chosen = answer_next or chosen
        return chosen

    def _takes_back_edge(self, step: Step, manifest: StepManifest) -> bool:
        """True when the step's own route is a back edge that still has passes left."""
        chosen = manifest.next
        if chosen is None or self.spec.index(chosen) > self.spec.index(step.key):
            return False
        used = self.store.record.loops.get(f"{step.key}->{chosen}", 0)
        return used < self.spec.max_loops[(step.key, chosen)]

    async def _run_gate(self, step: Step, gate: GateSpec) -> str | None:
        store, ctx = self.store, self.ctx
        record = store.record
        if record.pending_answer is None or record.pending_gate_key != gate.key:
            if record.open_gate is None or record.open_gate_key != gate.key:
                await self._open_gate(step, gate)
            else:  # the gate stayed open across a pause or a restart
                set_phase(store, Phase.awaiting_researcher)
        answer = await self._await_answer(gate.key)
        ctx.begin(step.key)
        chosen = gate.apply(ctx, answer)
        if inspect.isawaitable(chosen):
            chosen = await chosen
        if chosen is not None:
            self._check_edge(step.key, chosen)
        manifest = store.manifest(step.key)
        assert manifest is not None  # the step finished before its gates open
        manifest.gates[gate.key] = {"action": answer.action, "next": chosen}
        store.write_manifest(manifest)
        store.update(pending_answer=None, pending_gate_key=None)
        return chosen

    async def _open_gate(self, step: Step, gate: GateSpec) -> None:
        store = self.store
        prompt, items = gate.payload(self.ctx)
        selection = gate.selection(self.ctx) if gate.selection else None
        seq = store.record.gate_seq + 1
        if gate.kind == GateKind.question:
            options = [o for o in items if isinstance(o, GateOption)]
            model = Gate(
                gate_id=f"{gate.key}-{seq}",
                kind=gate.kind,
                step_key=step.key,
                header=gate.header,
                prompt=prompt,
                options=options,
                default_option_id=options[0].option_id if options else None,
                selection=selection,
                opened_at=now(),
                action=gate.action or None,
            )
        else:
            ids = [await self._draft(str(name)) for name in items]
            model = Gate(
                gate_id=f"{gate.key}-{seq}",
                kind=gate.kind,
                step_key=step.key,
                prompt=self.ctx.present_gate(prompt),
                artifact_ids=ids,
                selection=selection,
                opened_at=now(),
                action=gate.action or None,
            )
        store.update(open_gate=model, open_gate_key=gate.key, gate_seq=seq, gate_phase=step.phase)
        set_phase(store, Phase.awaiting_researcher)
        store.append_event(
            "run.gate_opened",
            payload=model.model_dump(mode="json"),
            phase=Phase.awaiting_researcher,
            step_key=step.key,
        )

    async def _await_answer(self, gate_key: str):
        while True:
            self.wake.clear()
            self.control.check()
            record = self.store.record
            if record.pending_answer is not None and record.pending_gate_key == gate_key:
                return record.pending_answer
            if record.finish_gap is not None:
                self.budget.ensure_open()  # the stage ends on its best output, gate unanswered
            await self.wake.wait()

    async def _ask(
        self,
        prompt: str,
        options: list[AskOption],
        default: str,
        header: str = "",
        data: dict[str, Any] | None = None,
        action: str = "",
    ) -> GateAnswer:
        """``ctx.ask`` in light mode: a question gate inside the running step. A gate that stayed
        open across a pause or a restart, or an answer that came meanwhile, is used as it is."""
        store = self.store
        record = store.record
        if record.pending_answer is None or record.pending_gate_key != ASK_GATE_KEY:
            gate = record.open_gate
            if gate is not None and record.open_gate_key == ASK_GATE_KEY and gate.prompt == prompt:
                set_phase(store, Phase.awaiting_researcher)
            else:
                self._open_ask_gate(prompt, options, default, header, data, action)
        answer = await self._await_answer(ASK_GATE_KEY)
        self.ctx.last_gate_id = f"{ASK_GATE_KEY}-{store.record.gate_seq}"
        return answer

    def _open_ask_gate(
        self,
        prompt: str,
        options: list[AskOption],
        default: str,
        header: str = "",
        data: dict[str, Any] | None = None,
        action: str = "",
    ) -> None:
        store = self.store
        step = self.spec.step(self.ctx.step_key)
        seq = store.record.gate_seq + 1
        model = Gate(
            gate_id=f"{ASK_GATE_KEY}-{seq}",
            kind=GateKind.question,
            step_key=step.key,
            header=header,
            prompt=prompt,
            options=[
                GateOption.model_validate({**o.model_dump(exclude={"id"}), "option_id": o.id})
                for o in options
            ],
            default_option_id=default,
            opened_at=now(),
            data=data or None,
            action=action or None,
        )
        store.update(
            open_gate=model, open_gate_key=ASK_GATE_KEY, gate_seq=seq, gate_phase=step.phase
        )
        set_phase(store, Phase.awaiting_researcher)
        store.append_event(
            "run.gate_opened",
            payload=model.model_dump(mode="json"),
            phase=Phase.awaiting_researcher,
            step_key=step.key,
        )

    def _close_ask(self) -> None:
        """The answer is stored: drop it and go back to the phase of the step."""
        store = self.store
        phase = store.record.gate_phase or self.spec.step(self.ctx.step_key).phase
        store.update(pending_answer=None, pending_gate_key=None, open_gate=None, open_gate_key=None)
        set_phase(store, phase)

    # -- inputs and artifacts -----------------------------------------------------------

    async def _fetch_inputs(self) -> None:
        if self.store.record.inputs_fetched:
            return
        for item in [*self.ctx.inputs, *self.ctx.history]:
            if item.path.is_file() and sha256(item.path.read_bytes()) == item.ref.sha256.lower():
                continue
            data = await self.platform.download(item.ref.download_url, item.ref.sha256)
            write_atomic(item.path, data)
        self.store.update(inputs_fetched=True)

    async def _draft(self, name: str) -> str:
        found = self.store.find_output(name)
        if found is None:
            raise StepError("GATE_ARTIFACT_MISSING", f"gate draft {name!r} is not a step output")
        return await self._upload(name, found[1], primary=False)

    async def _deliver_step(self, step: Step, manifest: StepManifest, primary: str) -> None:
        """With ``deliver_each_step``: upload the declared outputs of the step but the primary.
        An upload the Platform cannot take does not stop the run: the output goes up when the
        step is passed again, or at the end."""
        if not self.spec.deliver_each_step:
            return
        for name in self.spec.output_schemas:
            digest = manifest.outputs.get(name)
            if name == primary or digest is None:
                continue
            if digest == self.store.record.last_upload.get(name):
                continue  # what the Platform holds already
            try:
                await self._deliver(name, self.store.read_output(step.key, name))
            except PlatformClosed:
                raise
            except PlatformError as exc:
                logger.warning("upload of %s after step %s failed: %s", name, step.key, exc)

    async def _deliver(self, name: str, data: bytes) -> None:
        """Upload a non-primary output unless the last upload of its name carried these bytes.
        Bytes an earlier upload carried go up again when a later one replaced them."""
        last = self.store.record.last_upload.get(name)
        if last == sha256(data):
            return
        await self._upload(name, data, primary=False, fresh=last is not None)

    async def _deliver_during_step(self, name: str, data: bytes) -> None:
        """``ctx.deliver``: an output of the running step goes up now, as ``_deliver_step`` sends
        it when the step is done; an upload the Platform cannot take does not stop the step."""
        if name == self._primary:
            raise StepError("DELIVER_PRIMARY", f"{name!r} is the primary: it goes up at the end")
        try:
            await self._deliver(name, data)
        except PlatformClosed:
            raise
        except PlatformError as exc:
            logger.warning("upload of %s during step %s failed: %s", name, self.ctx.step_key, exc)

    async def _upload_for_step(self, name: str, schema_id: str, data: bytes, primary: bool) -> str:
        """``ctx.upload``: same path as every artifact; the cache makes a repeat return one id."""
        if not self.spec.allows_schema(schema_id):
            raise StepError(
                "ARTIFACT_SCHEMA_INVALID", f"schema {schema_id!r} is not allowed for this engine"
            )
        return await self._upload(name, data, primary=primary, schema_id=schema_id)

    async def _upload(
        self,
        name: str,
        data: bytes,
        *,
        primary: bool,
        metadata: dict | None = None,
        schema_id: str | None = None,
        fresh: bool = False,
    ) -> str:
        """Upload once per name, bytes and primary flag; ``fresh`` uploads again bytes a later
        upload of the name replaced."""
        store = self.store
        schema_id = schema_id or self.spec.output_schemas.get(name)
        if schema_id is None:
            raise StepError("ARTIFACT_UNDECLARED", f"output {name!r} is not in output_schemas")
        record = store.record
        digest = sha256(data)
        cache_key = f"{name}@{digest}@{int(primary)}"
        if cache_key in record.uploaded and not fresh:
            return record.uploaded[cache_key]
        # A stage that reads the research table keeps a floor in its settings; counts in the
        # others (a study's sample size in a literature record) are not rows of the table.
        floor = next(
            (v for k in MIN_CELL_FIELDS if (v := getattr(self.ctx.settings, k, None))), None
        )
        published = data
        if floor:
            # S3: a table-reading stage publishes no value that picks out a few rows; the part
            # that does is left out and marked, and the rest goes up
            shown = disclose(data, media_type(name), floor)
            published = shown.data
            metadata = {**(metadata or {}), **shown.notes(floor)}
        version = record.versions.get(schema_id, 0) + 1
        meta = ArtifactMeta(
            schema_id=schema_id,
            version=version,
            primary=primary,
            filename=name,
            media_type=media_type(name),
            sha256=sha256(published),
            review_round=record.attempt,
            metadata=metadata or {},
        )
        artifact_id = await self.platform.push_artifact(meta, published)
        store.update(
            uploaded={**record.uploaded, cache_key: artifact_id},
            last_upload={**record.last_upload, name: digest},
            versions={**record.versions, schema_id: version},
        )
        store.append_event(
            "artifact.delivered",
            payload={
                "artifact_id": artifact_id,
                "schema": schema_id,
                "version": version,
                "primary": primary,
            },
            phase=store.record.phase,
            step_key=store.record.step_key,
        )
        return artifact_id

    async def _publish(self, primary_name: str) -> None:
        store, spec = self.store, self.spec
        self._flush_usage()
        record = store.record
        review_complete: bool | None = None
        manifests = {step.key: store.valid(step.key) for step in spec.steps}  # no step writes now
        for manifest in manifests.values():
            if manifest is not None and manifest.review_complete is not None:
                review_complete = manifest.review_complete
        if record.incomplete:
            review_complete = False
        for name in spec.output_schemas:
            found = store.find_output(name, manifests)
            if name == primary_name or found is None:
                continue
            if spec.deliver_each_step:
                await self._deliver(name, found[1])  # most went up when their step was done
            else:
                await self._upload(name, found[1], primary=False)
        primary = store.find_output(primary_name, manifests)
        signals = store.find_output(SIGNALS_FILE, manifests)
        limits = store.find_output(STATED_LIMITS_FILE, manifests)
        if primary is None:
            if record.finish_gap is not None:
                raise StepError(
                    FAILURE_STAGE_TIME_LIMIT,
                    "The stage was ended at its time limit before it produced its main output. "
                    "Run the stage again with a longer time limit or a narrower question.",
                )
            raise StepError(
                "PRIMARY_ARTIFACT_MISSING",
                f"no step produced {primary_name!r} before the run ended",
            )
        artifact_id = await self._upload(
            primary_name,
            primary[1],
            primary=True,
            metadata={
                "review_complete": review_complete,
                "gaps": list(store.record.gaps),
                "assumptions": [a.model_dump(mode="json") for a in store.assumptions()],
                "signals": json.loads(signals[1]) if signals else [],
                "stated_limits": json.loads(limits[1]) if limits else [],
            },
        )
        final = spec.final_selection(self.ctx) if spec.final_selection else None
        store.update(phase=Phase.published, pause_reason=None, open_gate=None, open_gate_key=None)
        store.append_event(
            "run.published",
            payload=RunPublished(artifact_id=artifact_id, selection=final).model_dump(
                mode="json", exclude_none=True
            ),
            phase=Phase.published,
            step_key=store.record.step_key,
        )


def _file_name(artifact_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", artifact_id).lstrip(".") or "input"
