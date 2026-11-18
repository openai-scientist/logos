"""Run store: one directory per run, atomic writes, per-step manifests, append-only events.

runs_root/<engine_run_id>/
    request.json          the create request, without any key
    run.json              the mutable state of the run (RunRecord)
    events.jsonl          contract events, one per line, source_seq 1, 2, 3, ...
    assumptions.json      what the engine assumed instead of asking
    delivery.json         outbox cursor
    inputs/<artifact_id>  fetched input artifacts
    steps/<nn>-<key>/     outputs of a step + manifest.json (sha256 of inputs read and outputs)
    attempts/<n>/steps/   copies of the steps a back edge sent back, taken before they rerun
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_contract import (
    TERMINAL_PHASES,
    EventClass,
    EventEnvelope,
    FailureInfo,
    Gate,
    GateAnswer,
    InteractionMode,
    PauseReason,
    Phase,
    RunCreateRequest,
)
from pydantic import BaseModel, Field

from .host import LOG_SUFFIX
from .spec import OUTPUT_NAME, OutputValue


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value: OutputValue) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, dict | list):
        return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    raise TypeError(f"output must be bytes, str, dict or list, not {type(value).__name__}")


_REPLACE_TRIES = 5


def _replace(source: str, target: Path) -> None:
    """``os.replace``, retried for a moment: Windows refuses while a reader holds the target."""
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * 2**attempt)


def write_atomic(path: Path, data: bytes) -> None:
    """Write beside the target and ``os.replace`` it: a reader sees the old or the new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def now() -> datetime:
    return datetime.now(UTC)


class StepManifest(BaseModel):
    step: str
    attempt: int
    inputs: dict[str, str] = Field(default_factory=dict)  # "<step>/<name>" -> sha256 when read
    outputs: dict[str, str] = Field(default_factory=dict)  # name -> sha256
    next: str | None = None
    review_complete: bool | None = None
    gaps: list[str] = Field(default_factory=list)
    gates: dict[str, dict[str, Any]] = Field(default_factory=dict)  # gate key -> answer taken
    completed_at: datetime = Field(default_factory=now)


class Assumption(BaseModel):
    step: str
    attempt: int
    question: str
    options: list[str]
    default: str
    reason: str


class RunRecord(BaseModel):
    engine_run_id: str
    stage_run_id: str
    mode: InteractionMode
    #: Fingerprint of the engine code that ran it; a rerun reuses steps only from the same code.
    build: str | None = None
    phase: Phase = Phase.drafting
    step_key: str | None = None
    attempt: int = 1
    loops: dict[str, int] = Field(default_factory=dict)
    provider_pauses: int = 0  # consecutive provider pauses on the current step
    provider_step: str | None = None  # the step that paused; its completion resets the count
    #: Engine restarts while the run was in progress since a step last completed.
    restarts: int = 0
    #: ``shutdown`` stopped the runner on purpose; the next startup does not count a restart.
    clean_stop: bool = False
    pause_reason: PauseReason | None = None
    failure: FailureInfo | None = None
    open_gate: Gate | None = None
    open_gate_key: str | None = None
    gate_phase: Phase | None = None  # phase to return to when the gate closes
    gate_seq: int = 0
    pending_answer: GateAnswer | None = None
    pending_gate_key: str | None = None
    usage: dict[str, dict[str, int]] = Field(default_factory=dict)
    #: Tokens this stage run may use under the run budget; None: ``request.token_budget``.
    #: A resume with a raised budget sets it to the tokens already used plus the new budget.
    token_limit: int | None = None
    uploaded: dict[str, str] = Field(default_factory=dict)  # "<name>@<sha>@<primary>" -> id
    last_upload: dict[str, str] = Field(default_factory=dict)  # name -> sha256 of its last upload
    versions: dict[str, int] = Field(default_factory=dict)  # schema id -> last version
    incomplete: bool = False  # a limit ended the run early
    gaps: list[str] = Field(default_factory=list)
    #: The Platform asked the stage to end on its best output; the text goes into the gaps.
    finish_gap: str | None = None
    inputs_fetched: bool = False
    #: A revision run adopted steps of its prior run; a restart rebuilds ``ctx.revision`` from it.
    revision_reused: bool = False
    #: The step keys in order when the run was made; a run that reads this one opens it with them.
    step_keys: list[str] | None = None
    created_at: datetime = Field(default_factory=now)


class RunStore:
    def __init__(self, path: Path, step_keys: Sequence[str]):
        self.path = path
        self.step_keys = list(step_keys)
        self._lock = threading.RLock()
        self._subscribers: list[Callable[[EventEnvelope], None]] = []
        self.request = RunCreateRequest.model_validate_json((path / "request.json").read_bytes())
        self.record = RunRecord.model_validate_json((path / "run.json").read_bytes())
        self._last_seq: int | None = None  # read from the event log on first use
        self._read_mark = (0, 0)  # (highest source_seq read, byte offset after it)
        self._recover_terminal_commit()  # reads events, so it runs after _read_mark exists

    # -- creation -----------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        root: Path,
        request: RunCreateRequest,
        record: RunRecord,
        step_keys: Sequence[str],
    ) -> RunStore:
        path = root / record.engine_run_id
        wire = request.model_dump(mode="json", by_alias=True)
        for role in ("stage", "review"):
            wire["models"][role]["api_key"] = None  # keys live in memory only
        wire["integrations"] = {}
        record = record.model_copy(update={"step_keys": list(step_keys)})
        write_atomic(path / "request.json", json.dumps(wire).encode())
        write_atomic(path / "run.json", record.model_dump_json().encode())
        return cls(path, step_keys)

    def subscribe(self, callback: Callable[[EventEnvelope], None]) -> None:
        self._subscribers.append(callback)

    # -- run record ---------------------------------------------------------------------

    def update(self, **changes: Any) -> RunRecord:
        with self._lock:
            self._recover_terminal_commit()
            self.record = self.record.model_copy(update=changes)
            write_atomic(self.path / "run.json", self.record.model_dump_json().encode())
            return self.record

    def finish(self, phase: Phase, failure: FailureInfo | None = None) -> EventEnvelope | None:
        """Commit a terminal state and its lifecycle event through one recoverable journal."""
        event_type = {Phase.failed: "run.failed", Phase.cancelled: "run.cancelled"}.get(phase)
        if event_type is None:
            raise ValueError(f"{phase.value} is not a terminal phase")
        if phase == Phase.failed and (
            failure is None or not isinstance(failure.code, str) or not failure.code.strip()
        ):
            failure = FailureInfo(
                code="ENGINE_ERROR",
                message=(
                    failure.message
                    if failure and failure.message
                    else "The engine failed without a failure detail."
                ),
            )
        if phase != Phase.failed and failure is not None:
            raise ValueError("only a failed run can carry failure details")

        with self._lock:
            self._recover_terminal_commit()
            if self.record.phase in TERMINAL_PHASES:
                return None
            new_record = self.record.model_copy(
                update={
                    "phase": phase,
                    "failure": failure,
                    "pause_reason": None,
                    "open_gate": None,
                    "open_gate_key": None,
                }
            )
            payload = failure.model_dump(mode="json") if failure else {}
            event = EventEnvelope(
                source_seq=self.last_seq + 1,
                type=event_type,
                event_class=EventClass.lifecycle,
                phase=phase,
                step_key=self.record.step_key,
                payload=payload,
                occurred_at=now(),
            )
            write_atomic(
                self.path / "terminal.commit.json",
                json.dumps(
                    {
                        "record": new_record.model_dump(mode="json"),
                        "event": event.model_dump(mode="json", by_alias=True),
                    },
                    ensure_ascii=False,
                ).encode(),
            )
            self._recover_terminal_commit()

        for callback in self._subscribers:
            with suppress(Exception):
                callback(event)
        return event

    def ensure_failed_terminal(self) -> None:
        """Repair a failed record that predates terminal commits or lacks its failure event."""
        with self._lock:
            self._recover_terminal_commit()
            if self.record.phase != Phase.failed:
                return
            failure = self.record.failure or FailureInfo(
                code="ENGINE_ERROR",
                message="The engine failed without a failure detail. Retry this stage.",
            )
            failed_event = next(
                (
                    event
                    for event in self._events_without_recovery(0, 10**9)
                    if event.type == "run.failed"
                ),
                None,
            )
            if failed_event is not None:
                if self.record.failure is None:
                    try:
                        failure = FailureInfo.model_validate(failed_event.payload)
                    except ValueError:
                        pass
                    else:
                        self.update(failure=failure)
                if self.record.failure is not None:
                    return
            event = EventEnvelope(
                source_seq=self.last_seq + 1,
                type="run.failed",
                event_class=EventClass.lifecycle,
                phase=Phase.failed,
                step_key=self.record.step_key,
                payload=failure.model_dump(mode="json"),
                occurred_at=now(),
            )
            repaired = self.record.model_copy(update={"failure": failure})
            write_atomic(
                self.path / "terminal.commit.json",
                json.dumps(
                    {
                        "record": repaired.model_dump(mode="json"),
                        "event": event.model_dump(mode="json", by_alias=True),
                    },
                    ensure_ascii=False,
                ).encode(),
            )
            self._recover_terminal_commit()

    def _recover_terminal_commit(self) -> None:
        """Finish a terminal commit left between its atomic journal and materialized files."""
        path = self.path / "terminal.commit.json"
        try:
            body = json.loads(path.read_bytes())
        except FileNotFoundError:
            return
        record = RunRecord.model_validate(body["record"])
        event = EventEnvelope.model_validate(body["event"])
        write_atomic(self.path / "run.json", record.model_dump_json().encode())
        existing = self._events_without_recovery(event.source_seq - 1, 10**9)
        if not any(item.source_seq == event.source_seq for item in existing):
            with open(self.path / "events.jsonl", "ab") as handle:
                handle.write(
                    (json.dumps(event.model_dump(mode="json", by_alias=True)) + "\n").encode()
                )
                handle.flush()
                os.fsync(handle.fileno())
        self.record = record
        self._last_seq = None
        path.unlink()

    # -- steps --------------------------------------------------------------------------

    def step_dir(self, step_key: str) -> Path:
        return self.path / "steps" / f"{self.step_keys.index(step_key) + 1:02d}-{step_key}"

    def write_output(self, step_key: str, name: str, value: OutputValue) -> str:
        if not OUTPUT_NAME.match(name) or ".." in name or name == "manifest.json":
            raise ValueError(f"unsafe output name {name!r}")
        data = encode(value)
        write_atomic(self.step_dir(step_key) / name, data)
        return sha256(data)

    def read_output(self, step_key: str, name: str) -> bytes:
        return (self.step_dir(step_key) / name).read_bytes()

    def output_exists(self, step_key: str, name: str) -> bool:
        return (self.step_dir(step_key) / name).is_file()

    def manifest(self, step_key: str) -> StepManifest | None:
        try:
            return StepManifest.model_validate_json(
                (self.step_dir(step_key) / "manifest.json").read_bytes()
            )
        except (OSError, ValueError):
            return None

    def write_manifest(self, manifest: StepManifest) -> None:
        write_atomic(
            self.step_dir(manifest.step) / "manifest.json", manifest.model_dump_json().encode()
        )
        if self.record.restarts:
            self.update(restarts=0)  # a step finished: the engine is not stuck in a crash loop

    def valid(self, step_key: str) -> StepManifest | None:
        """The manifest when its outputs and its upstream inputs still have their recorded hashes.

        An input read from the same or a later step is feedback of a loop (a review of this
        step's own output): it explains why the step reran but must not make it stale."""
        manifest = self.manifest(step_key)
        if manifest is None or manifest.step != step_key:
            return None
        for name, digest in manifest.outputs.items():
            if self._hash(self.step_dir(step_key) / name) != digest:
                return None
        position = self.step_keys.index(step_key)
        for ref, digest in manifest.inputs.items():
            step, name = ref.split("/", 1)
            if self.step_keys.index(step) >= position:
                continue
            if self._hash(self.step_dir(step) / name) != digest:
                return None
        return manifest

    @staticmethod
    def _hash(path: Path) -> str | None:
        try:
            return sha256(path.read_bytes())
        except OSError:
            return None

    def archive(self, step_keys: Sequence[str], attempt: int) -> None:
        """Copy the steps to attempts/<attempt>/ and drop their manifests, stored questions,
        saved agent messages and agent logs so they rerun with fresh samples."""
        for key in step_keys:
            source = self.step_dir(key)
            if source.is_dir():
                target = self.path / "attempts" / str(attempt) / "steps" / source.name
                shutil.copytree(source, target, dirs_exist_ok=True)
            with suppress(FileNotFoundError):
                (source / "manifest.json").unlink()
            stale = [source / "asked.json", *source.glob("agent-*.json")]
            for path in [*stale, *source.glob("agent-*" + LOG_SUFFIX)]:
                path.unlink(missing_ok=True)

    def adopt_finished_steps(self, prior: RunStore, *, stop_at: str | None = None) -> list[str]:
        """Copy the leading steps of ``prior`` that are valid there; stop at the first that is not,
        or before ``stop_at``.

        A step's stored questions and saved agent messages stay behind, so a step that failed
        starts clean. Returns the copied step keys."""
        copied: list[str] = []
        skip = shutil.ignore_patterns("asked.json", "agent-*.json", ".tmp-*")
        for key in self.step_keys:
            if key == stop_at or key not in prior.step_keys or prior.valid(key) is None:
                break
            shutil.copytree(prior.step_dir(key), self.step_dir(key), ignore=skip)
            copied.append(key)
        return copied

    def find_output(
        self, name: str, manifests: dict[str, StepManifest | None] | None = None
    ) -> tuple[str, bytes] | None:
        """The latest valid step output called ``name``: (step key, content). ``manifests`` are
        ``valid()`` results already taken, when nothing was written since (each one hashes)."""
        for key in reversed(self.step_keys):
            manifest = self.valid(key) if manifests is None else manifests.get(key)
            if manifest is not None and name in manifest.outputs:
                return key, self.read_output(key, name)
        return None

    # -- events -------------------------------------------------------------------------

    @property
    def last_seq(self) -> int:
        with self._lock:
            if self._last_seq is None:
                events = self.events(0, 10**9)
                self._last_seq = events[-1].source_seq if events else 0
            return self._last_seq

    def append_event(
        self,
        type: str,
        *,
        klass: EventClass = EventClass.lifecycle,
        payload: dict[str, Any] | None = None,
        phase: Phase | None = None,
        step_key: str | None = None,
        actor: str | None = None,
        summary: str | None = None,
        refs: list[str] | None = None,
    ) -> EventEnvelope:
        with self._lock:
            self._recover_terminal_commit()
            event = EventEnvelope(
                source_seq=self.last_seq + 1,
                type=type,
                event_class=klass,
                phase=phase,
                step_key=step_key,
                actor=actor,
                summary=summary,
                refs=refs or [],
                payload=payload or {},
                occurred_at=now(),
            )
            line = json.dumps(event.model_dump(mode="json", by_alias=True)) + "\n"
            with open(self.path / "events.jsonl", "ab") as handle:
                handle.write(line.encode())
                handle.flush()
                os.fsync(handle.fileno())
            self._last_seq = event.source_seq
        for callback in self._subscribers:
            callback(event)
        return event

    def events(self, after: int, limit: int) -> list[EventEnvelope]:
        with self._lock:
            self._recover_terminal_commit()
            return self._events_without_recovery(after, limit)

    def _events_without_recovery(self, after: int, limit: int) -> list[EventEnvelope]:
        """The events with source_seq above ``after``, in file order, at most ``limit``.

        The store remembers how far it has read: the byte offset of a line end and the highest
        sequence before it. A read whose ``after`` is at least that sequence starts at the offset,
        so delivering a run reads each line once instead of the whole log per batch."""
        with self._lock:
            top, start = self._read_mark
        if top > after:
            top, start = 0, 0
        try:
            with open(self.path / "events.jsonl", "rb") as handle:
                handle.seek(start)
                raw = handle.read()
        except OSError:
            return []
        found: list[EventEnvelope] = []
        pos = 0
        while pos < len(raw) and len(found) < limit:
            end = raw.find(b"\n", pos)
            line = raw[pos:] if end < 0 else raw[pos:end]
            seq = _line_seq(line)
            if seq is None or seq > after:
                try:
                    event = EventEnvelope.model_validate_json(line)
                except ValueError:
                    event = None  # a torn last line from a crash
                if event is not None:
                    seq = event.source_seq
                    if seq > after:
                        found.append(event)
            if end < 0:
                break  # a line still being written: read it again next time
            top, pos = max(top, seq or 0), end + 1
        with self._lock:
            if start + pos > self._read_mark[1]:
                self._read_mark = (top, start + pos)
        return found

    # -- assumptions --------------------------------------------------------------------

    def assumptions(self) -> list[Assumption]:
        try:
            return [
                Assumption.model_validate(a)
                for a in json.loads((self.path / "assumptions.json").read_bytes())
            ]
        except (OSError, ValueError):
            return []

    def add_assumption(self, item: Assumption) -> bool:
        """Record once per (step, attempt, question); False when it was already there."""
        with self._lock:
            items = self.assumptions()
            if any(
                (a.step, a.attempt, a.question) == (item.step, item.attempt, item.question)
                for a in items
            ):
                return False
            self._write_assumptions([*items, item])
            return True

    def _write_assumptions(self, items: list[Assumption]) -> None:
        data = json.dumps([a.model_dump(mode="json") for a in items], indent=2)
        write_atomic(self.path / "assumptions.json", data.encode())

    # -- outbox cursor ------------------------------------------------------------------

    def delivery(self) -> dict[str, Any]:
        try:
            data = json.loads((self.path / "delivery.json").read_bytes())
        except (OSError, ValueError):
            data = {}
        return {
            "delivered_seq": int(data.get("delivered_seq", 0)),
            "closed": bool(data.get("closed")),
        }

    def set_delivery(self, delivered_seq: int | None = None, closed: bool | None = None) -> None:
        with self._lock:
            state = self.delivery()
            if delivered_seq is not None:
                state["delivered_seq"] = delivered_seq
            if closed is not None:
                state["closed"] = closed
            write_atomic(self.path / "delivery.json", json.dumps(state).encode())


_SEQ_PREFIX = b'{"source_seq": '


def _line_seq(line: bytes) -> int | None:
    """The sequence number at the start of an event line as append_event writes it, read without
    parsing the line; None when the line does not start that way."""
    if not line.startswith(_SEQ_PREFIX):
        return None
    digits = line[len(_SEQ_PREFIX) : line.find(b",", len(_SEQ_PREFIX))]
    return int(digits) if digits.isdigit() else None


_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def open_prior(
    store: RunStore, *, on_unfinished: Callable[[str], None] | None = None
) -> RunStore | None:
    """The run named by ``store.request.inputs.prior_engine_run_id``, opened read-only with the
    step list it recorded itself. None when there is no such run, it cannot be read, it recorded
    no step list, or it has not finished (``on_unfinished`` hears the run id of that last case).
    Never raises: a step must not fail because its prior run is damaged."""
    prior_id = store.request.inputs.prior_engine_run_id
    if not prior_id or not _RUN_ID.match(prior_id) or prior_id == store.record.engine_run_id:
        return None
    path = store.path.parent / prior_id
    try:
        record = RunRecord.model_validate_json((path / "run.json").read_bytes())
        if record.step_keys is None:
            return None
        prior = RunStore(path, record.step_keys)
    except (OSError, ValueError):
        return None
    if prior.record.phase not in TERMINAL_PHASES:
        if on_unfinished is not None:
            on_unfinished(prior_id)
        return None
    return prior
