"""RunContext: everything a step may touch. Steps never see the store, HTTP or the outbox."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, TypeVar

from logos_contract import (
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    ArtifactRef,
    EventClass,
    Finding,
    InteractionMode,
    ModelConfig,
    ModelRole,
    Models,
    PauseReason,
    ResearchProfile,
    ReviewCompleted,
    ReviewFindings,
    RevisionDiff,
    RevisionItem,
    RevisionResponse,
    RunCreateRequest,
)
from pydantic import SecretStr

from .spec import OutputValue, SpecError
from .store import Assumption, RunStore, encode, sha256


class RunInterrupted(Exception):
    """Raised by ``ctx.checkpoint()`` when the run must stop at once."""


class RunPaused(RunInterrupted):
    def __init__(self, reason: PauseReason):
        super().__init__(f"run paused: {reason.value}")
        self.reason = reason


class RunCancelled(RunInterrupted):
    pass


class StepError(Exception):
    """A step failure with a stable error code (UPPER_SNAKE) for FailureInfo."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class CredentialsMissing(StepError):
    def __init__(self) -> None:
        super().__init__("CREDENTIALS_REQUIRED", "the run has no model keys in memory")


class RunControl:
    """Pause and cancel requests. Thread-safe: steps in worker threads read it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pause: PauseReason | None = None
        self._cancel = False

    def request_pause(self, reason: PauseReason = PauseReason.researcher) -> None:
        with self._lock:
            self._pause = reason

    def request_cancel(self) -> None:
        with self._lock:
            self._cancel = True

    def clear_pause(self) -> None:
        with self._lock:
            self._pause = None

    @property
    def cancelled(self) -> bool:
        return self._cancel

    @property
    def pause_reason(self) -> PauseReason | None:
        return self._pause

    def check(self) -> None:
        if self._cancel:
            raise RunCancelled("run cancelled")
        if self._pause is not None:
            raise RunPaused(self._pause)


class UsageMeter:
    """Token counts by role. The runner turns them into ``run.cost`` events."""

    def __init__(self, start: Mapping[str, Mapping[str, int]] | None = None):
        self._lock = threading.Lock()
        self._by_role: dict[str, dict[str, int]] = {
            role: dict(counts) for role, counts in (start or {}).items()
        }

    def add(self, role: ModelRole | str, input_tokens: int, output_tokens: int) -> None:
        name = ModelRole(role).value
        with self._lock:
            counts = self._by_role.setdefault(name, {"input_tokens": 0, "output_tokens": 0})
            counts["input_tokens"] += max(0, int(input_tokens))
            counts["output_tokens"] += max(0, int(output_tokens))

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {role: dict(counts) for role, counts in self._by_role.items()}

    @property
    def total(self) -> int:
        with self._lock:
            return sum(sum(c.values()) for c in self._by_role.values())


@dataclass(frozen=True)
class Limits:
    llm_token_cap: int
    max_auto_revisions: int
    budget_usd: Decimal


@dataclass(frozen=True)
class InputFile:
    ref: ArtifactRef
    path: Path


@dataclass
class Secrets:
    """Model and integration keys. Kept in memory only, never written to disk."""

    models: Models
    integrations: dict[str, SecretStr]


# (role, model config, usage meter, run settings) -> an LLM client of the engine's choosing.
# The settings are the engine's settings model for this run (see EngineSpec.settings_model).
ClientFactory = Callable[[ModelRole, ModelConfig, UsageMeter, Any], Any]
_T = TypeVar("_T")
#: File names of the review artifacts that ``publish_review`` and ``publish_revision`` upload.
REVIEW_FINDINGS_FILE = "review_findings.json"
REVISION_DIFF_FILE = "revision_diff.json"
REVISION_RESPONSE_FILE = "revision_response.json"
# (name, schema id, bytes, primary) -> the Platform artifact id. Bound by the runner.
Uploader = Callable[[str, str, bytes, bool], Awaitable[str]]


class RunContext:
    def __init__(
        self,
        *,
        engine_key: str,
        store: RunStore,
        request: RunCreateRequest,
        secrets: Secrets,
        client_factory: ClientFactory,
        control: RunControl,
        usage: UsageMeter,
        settings: Any,
        limits: Limits,
        inputs: list[InputFile],
        history: list[InputFile] | None = None,
    ):
        self._engine_key = engine_key
        self._store = store
        self._secrets = secrets
        self._factory = client_factory
        self._control = control
        self._clients: dict[ModelRole, Any] = {}
        self._written: dict[str, str] = {}
        self._deps: dict[str, str] = {}
        self.request = request
        self.usage = usage
        self.settings = settings  # the engine's settings model, merged with EngineBaseSettings
        self.limits = limits
        self.inputs = inputs
        self.history = history or []  # superseded outputs of a sent-back stage, in request order
        self.step_key = ""
        self.new_assumptions: list[Assumption] = []
        self._uploader: Uploader | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_uploader(self, uploader: Uploader, loop: asyncio.AbstractEventLoop) -> None:
        """Runner only: where ``upload`` sends artifacts, and the loop that owns the HTTP client."""
        self._uploader = uploader
        self._loop = loop

    # -- run facts ----------------------------------------------------------------------

    @property
    def engine_key(self) -> str:
        return self._engine_key

    @property
    def run_id(self) -> str:
        return self._store.record.engine_run_id

    @property
    def attempt(self) -> int:
        return self._store.record.attempt

    @property
    def mode(self) -> InteractionMode:
        return self._store.record.mode

    @property
    def profile(self) -> ResearchProfile:
        return self.request.profile

    @property
    def params(self) -> dict[str, Any]:
        return self.request.inputs.params

    @property
    def integrations(self) -> Mapping[str, SecretStr]:
        return self._secrets.integrations

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def llm(self, role: ModelRole | str = ModelRole.stage) -> Any:
        """The client for ``stage`` or ``review``, built once per run by the engine's factory."""
        role = ModelRole(role)
        if role not in self._clients:
            config = getattr(self._secrets.models, role.value)
            self._clients[role] = self._factory(role, config, self.usage, self.settings)
        return self._clients[role]

    def llm_tools(self, role: ModelRole | str = ModelRole.stage) -> Any:
        """The ``role`` client as a tool-calling LLM (``agent.ToolCallingLLM``), for agents.
        Raises ``SpecError`` when the engine's client factory builds a client without it."""
        client = self.llm(role)
        complete = getattr(client, "complete", None)
        try:
            params = list(inspect.signature(complete).parameters) if complete else []
        except (TypeError, ValueError):
            params = []
        if len(params) < 2:
            raise SpecError(
                f"engine {self._engine_key!r}: the {ModelRole(role).value} client has no "
                "complete(messages, tools); an agent step needs a tool-calling client"
            )
        return client

    # -- step lifecycle (runner only) ---------------------------------------------------

    def begin(self, step_key: str) -> None:
        self.step_key = step_key
        self._written = {}
        self._deps = {}
        self.new_assumptions = []

    @property
    def written(self) -> dict[str, str]:
        return self._written

    @property
    def dependencies(self) -> dict[str, str]:
        return self._deps

    # -- outputs ------------------------------------------------------------------------

    def write(self, name: str, value: OutputValue) -> None:
        """Save an output of this step now; it is part of the step even if the step returns
        a different StepResult.outputs."""
        self._written[name] = self._store.write_output(self.step_key, name, value)

    def read_bytes(self, step_key: str, name: str) -> bytes:
        """Read an output of any step. The hash is recorded so the step reruns when it changes."""
        data = self._store.read_output(step_key, name)
        self._deps[f"{step_key}/{name}"] = sha256(data)
        return data

    def read_text(self, step_key: str, name: str) -> str:
        return self.read_bytes(step_key, name).decode("utf-8")

    def read_json(self, step_key: str, name: str) -> Any:
        return json.loads(self.read_bytes(step_key, name))

    def exists(self, step_key: str, name: str) -> bool:
        return self._store.output_exists(step_key, name)

    async def upload(
        self, name: str, schema_id: str, body: OutputValue, primary: bool = False
    ) -> str:
        """Upload an artifact now and return its Platform id (for async steps). The schema must be
        ``<engine_key>.*`` or a contract schema. Repeating the call with the same name and body
        returns the same id."""
        uploader = self._require_uploader()
        self.checkpoint()
        return await uploader(name, schema_id, encode(body), primary)

    def upload_blocking(
        self, name: str, schema_id: str, body: OutputValue, primary: bool = False
    ) -> str:
        """``upload`` for sync steps (run in a worker thread); never call it from async code."""
        return self._blocking(self.upload(name, schema_id, body, primary))

    def _blocking(self, call: Coroutine[Any, Any, _T]) -> _T:
        if self._loop is None:
            call.close()
            raise RuntimeError("upload is only available while a run is being driven")
        return asyncio.run_coroutine_threadsafe(call, self._loop).result()

    def _require_uploader(self) -> Uploader:
        if self._uploader is None:
            raise RuntimeError("upload is only available while a run is being driven")
        return self._uploader

    # -- reporting ----------------------------------------------------------------------

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        """An engine-specific activity event; the type must start with ``<engine_key>.``."""
        if not activity_type.startswith(self._engine_key + "."):
            raise ValueError(f"activity type must start with {self._engine_key + '.'!r}")
        self.checkpoint()
        self._store.append_event(
            activity_type,
            klass=EventClass.activity,
            payload=payload,
            phase=self._store.record.phase,
            step_key=self.step_key,
            actor=self._engine_key,
            summary=summary or str(payload.get("summary") or activity_type),
        )

    def review_completed(
        self, round: int, passed: bool, artifact_id: str | None, error: str | None = None
    ) -> None:
        """The contract's ``review.completed`` lifecycle event: ``artifact_id`` is the uploaded
        findings artifact (None when the review failed, with ``error`` set)."""
        payload = ReviewCompleted(
            round=round, passed=passed, artifact_id=artifact_id, error=error
        ).model_dump(mode="json")
        self.checkpoint()
        self._store.append_event(
            "review.completed",
            payload=payload,
            phase=self._store.record.phase,
            step_key=self.step_key,
        )

    async def publish_review(
        self,
        round: int,
        draft: tuple[str, str, OutputValue],
        findings: Sequence[Finding],
        passed: bool,
        error: str | None = None,
    ) -> str:
        """Publish one review: upload the draft ``(name, schema id, body)``, the findings that
        name it (``reviewed_artifact_id``; an anchor without an artifact gets the draft) and the
        ``review.completed`` event. Returns the id of the findings artifact. ``error`` marks a
        review that could not be completed; the findings then say what was inspected."""
        draft_id = await self.upload(*draft)
        report = ReviewFindings(
            round=round,
            reviewed_artifact_id=draft_id,
            reviewer_model=self.request.models.review.model,
            findings=[
                f
                if f.anchor.artifact_id
                else f.model_copy(
                    update={"anchor": f.anchor.model_copy(update={"artifact_id": draft_id})}
                )
                for f in findings
            ],
            passed=passed,
        )
        findings_id = await self.upload(
            REVIEW_FINDINGS_FILE, REVIEW_FINDINGS, report.model_dump(mode="json")
        )
        self.review_completed(round, passed, findings_id, error)
        return findings_id

    async def publish_revision(
        self,
        round: int,
        before_id: str,
        after_id: str,
        diff: str,
        response: Sequence[RevisionItem],
    ) -> None:
        """Publish a revision of the round: the unified ``diff`` between the two uploaded drafts
        and the answer to each finding. Upload the two drafts first (``upload``)."""
        wire = RevisionDiff(
            round=round, artifact_before=before_id, artifact_after=after_id, patch=diff
        )
        answer = RevisionResponse(
            round=round,
            artifact_before=before_id,
            artifact_after=after_id,
            items=list(response),
        )
        await self.upload(REVISION_DIFF_FILE, REVISION_DIFF, wire.model_dump(mode="json"))
        await self.upload(REVISION_RESPONSE_FILE, REVISION_RESPONSE, answer.model_dump(mode="json"))

    def publish_review_blocking(
        self,
        round: int,
        draft: tuple[str, str, OutputValue],
        findings: Sequence[Finding],
        passed: bool,
        error: str | None = None,
    ) -> str:
        """``publish_review`` for sync steps (run in a worker thread)."""
        return self._blocking(self.publish_review(round, draft, findings, passed, error))

    def publish_revision_blocking(
        self,
        round: int,
        before_id: str,
        after_id: str,
        diff: str,
        response: Sequence[RevisionItem],
    ) -> None:
        """``publish_revision`` for sync steps (run in a worker thread)."""
        self._blocking(self.publish_revision(round, before_id, after_id, diff, response))

    def assume(self, question: str, options: list[str], default: str, reason: str) -> str:
        """Record a question the run does not wait for (R3) and return the default."""
        if options and default not in options:
            raise ValueError("default must be one of the options")
        item = Assumption(
            step=self.step_key,
            attempt=self.attempt,
            question=question,
            options=options,
            default=default,
            reason=reason,
        )
        if self._store.add_assumption(item):
            self.new_assumptions.append(item)
            self.emit(
                f"{self._engine_key}.assumption",
                {"question": question, "default": default, "reason": reason},
                summary=f"Assumed {default!r} for: {question}",
            )
        return default

    def checkpoint(self) -> None:
        """Call between slow units of work: raises when the run is paused or cancelled."""
        self._control.check()
