"""KernelHost: the one process that holds the docker socket and runs the study kernels.

Each study has one kernel, a long-lived container that ``DockerKernel`` starts with the bundle
sandbox's isolation flags (``DockerSandbox.command``: no network, a read-only root, a non-root
user, no capability, no new privilege, capped memory, processes and scratch space) and no host
folder: tables go in as Parquet on its stdin. Each Workspace of the study has its own namespace in
that kernel. A host without the docker command or the kernel image answers every request
``sandbox_unavailable``; code never runs without isolation. The only other launcher,
``UnsafeLocalKernel``, lives in the tests, and ``KernelHost`` refuses it outside pytest.

Every value code emits passes ``logos_agent.CellDisclosure`` here before it leaves; when it is
withheld the reply is ``withheld`` with the reason and no value. That check is the only rule of
what may leave: the kernel is read as untrusted, and an error leaves only as the name of a builtin
exception and a line number.

Each ``exec`` and ``step`` is a ``Run``: its code, the hashes of the Workspace's tables, the
image's hash, the library versions, the seed, the outputs and their hash. The study's log holds
its loads, resets and runs in order; ``replay`` runs a log in a new kernel and names the first run
whose hash differs. A command that passes its time limit kills the kernel and answers ``timeout``;
the next command starts a new kernel and restores it from the log. A kernel unused for
``idle_seconds`` stops the same way, and at most ``max_kernels`` run at once: a study past that
takes the slot of the kernel used longest ago that is not running a command, or waits for one.

``serve`` puts the host behind HTTP (``POST /<op>`` with the service key) for
``logos_exec.KernelClient``; ``main`` runs it from the ``KERNEL_HOST_*`` environment."""

from __future__ import annotations

import base64
import builtins
import contextlib
import hashlib
import hmac
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal, Protocol

from logos_agent import CellDisclosure, Disclosure, Withheld

from .sandbox import DEFAULT_CPUS, DEFAULT_MEMORY, DEFAULT_TMPFS, DockerSandbox

KERNEL_IMAGE = "logos-kernel:latest"
#: The most JSON the outputs of one run may take.
OUTPUT_BYTES = 256 * 1024
#: The longest reply line the host reads; the rest of a longer one is dropped.
_LINE_BYTES = OUTPUT_BYTES + 64 * 1024
DEFAULT_SECONDS = 60.0
MAX_SECONDS = 3600.0
IDLE_SECONDS = 30 * 60.0
MAX_KERNELS = 4
#: How long a command waits for a free kernel slot before it gives up.
QUEUE_SECONDS = 300.0
#: Time a new kernel has to say hello.
START_SECONDS = 120.0
SERVICE_KEY_HEADER = "X-Service-Key"
OPS = ("load", "exec", "step", "digest", "reset", "log", "replay")

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_HEX = re.compile(r"[0-9a-f]{64}")
_RESERVED = frozenset({"emit", "seed", "pd", "np"})
_ERRORS = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
)
Status = Literal["ok", "withheld", "failed", "timeout"]


class Unavailable(Exception):  # noqa: N818 - it names the reply
    """No isolated kernel can start on this host."""


class _Lost(Exception):  # noqa: N818
    """The kernel did not answer: ``kind`` is ``timeout`` or ``failed``."""

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail

    def reply(self) -> dict:
        return {"status": self.kind, "error": self.detail}


class KernelProcess:
    """One running kernel: its process, the reply lines it wrote, and how to stop it."""

    def __init__(self, process: subprocess.Popen, stop: Callable[[], None]) -> None:
        self.process = process
        self._stop = stop
        self._lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        stdout = self.process.stdout
        while True:
            line = stdout.readline(_LINE_BYTES + 1)
            if not line:
                self._lines.put(None)
                return
            if len(line) > _LINE_BYTES:
                while line and not line.endswith(b"\n"):
                    line = stdout.readline(_LINE_BYTES)
                self._lines.put(b"")
                continue
            self._lines.put(line)

    def receive(self, rid: str, seconds: float) -> dict:
        """The reply to request ``rid``; lines with another id are dropped."""
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise _Lost("timeout", "the command passed its time limit")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise _Lost("failed", "the kernel exited")
            if line == b"":
                return {"id": rid, "ok": False, "error": "output_too_large", "line": None}
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if isinstance(reply, dict) and reply.get("id") == rid:
                return reply

    def ask(self, request: dict, seconds: float) -> dict:
        rid = uuid.uuid4().hex
        try:
            self.process.stdin.write(json.dumps({"id": rid, **request}).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise _Lost("failed", "the kernel exited") from exc
        return self.receive(rid, seconds)

    def stop(self) -> None:
        with contextlib.suppress(Exception):
            self._stop()
        with contextlib.suppress(Exception):
            self.process.kill()
        with contextlib.suppress(Exception):
            self.process.wait(timeout=10)


class Launcher(Protocol):
    def start(self, name: str) -> tuple[KernelProcess, str]:
        """A started kernel and the hash of its image; raises ``Unavailable``."""
        ...


@dataclass(frozen=True)
class DockerKernel:
    """Starts a kernel as a container of ``image`` with the bundle sandbox's flags."""

    image: str = KERNEL_IMAGE
    runtime: str | None = None  # "runsc" runs the kernel under gVisor
    memory: str = DEFAULT_MEMORY
    cpus: str = DEFAULT_CPUS
    tmpfs: str = DEFAULT_TMPFS

    def command(self, name: str) -> list[str]:
        flags = DockerSandbox(self.image, self.runtime, self.memory, self.cpus, self.tmpfs)
        return flags.command(name)

    def start(self, name: str) -> tuple[KernelProcess, str]:
        if shutil.which("docker") is None:
            raise Unavailable("the docker command is not installed")
        try:
            found = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", self.image],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise Unavailable("docker did not answer") from exc
        if found.returncode != 0:
            raise Unavailable(f"no {self.image} image on this host")
        try:
            process = subprocess.Popen(
                self.command(name),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise Unavailable("the docker command is not installed") from exc

        def remove() -> None:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)

        return KernelProcess(process, remove), found.stdout.strip()


@dataclass(frozen=True)
class Run:
    """One ``exec`` or ``step``, as evidence: running ``code`` with ``seed`` on ``tables`` (name
    to digest) in ``image`` gives outputs whose hash is ``output_hash``, and for a step a table
    whose digest is ``digest``. ``outputs`` are what passed the disclosure check (None when
    withheld or failed)."""

    op: Literal["exec", "step"]
    workspace: str
    code: str
    tables: dict[str, str]
    image: str
    versions: dict[str, str]
    seed: int
    seconds: float
    status: Status
    outputs: dict | None = None
    output_hash: str | None = None
    table: str | None = None
    digest: str | None = None
    error: str | None = None
    line: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def output_hash(outputs: Any) -> str:
    body = json.dumps(outputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass
class _Study:
    lock: threading.Lock = field(default_factory=threading.Lock)
    kernel: KernelProcess | None = None
    image: str = ""
    versions: dict[str, str] = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    tables: dict[tuple[str, str], str] = field(default_factory=dict)
    blobs: dict[str, bytes] = field(default_factory=dict)
    used: float = 0.0
    busy: bool = False


def _check_id(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{what} must be 1 to 64 letters, digits, '_', '.' or '-'")
    return value


def _check_name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value.isidentifier()
        or len(value) > 64
        or value in _RESERVED
        or value.startswith("__")
    ):
        raise ValueError("a table name must be a Python identifier, not emit, seed, pd or np")
    return value


def _unavailable(exc: Unavailable) -> dict:
    return {"status": "sandbox_unavailable", "detail": str(exc)}


class KernelHost:
    def __init__(
        self,
        launcher: Launcher | None = None,
        *,
        disclosure: Disclosure | None = None,
        seconds: float = DEFAULT_SECONDS,
        max_kernels: int = MAX_KERNELS,
        idle_seconds: float = IDLE_SECONDS,
        queue_seconds: float = QUEUE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        launcher = launcher or DockerKernel()
        unsafe_test = "pytest" in sys.modules and type(launcher).__name__ == "UnsafeLocalKernel"
        if not isinstance(launcher, DockerKernel) and not unsafe_test:
            raise TypeError("a kernel runs only in an isolated container (DockerKernel)")
        if max_kernels < 1:
            raise ValueError("max_kernels must be at least 1")
        self.launcher = launcher
        self.disclosure = disclosure or CellDisclosure()
        self.seconds = seconds
        self.max_kernels = max_kernels
        self.idle_seconds = idle_seconds
        self.queue_seconds = queue_seconds
        self.clock = clock
        self._studies: dict[str, _Study] = {}
        self._running = 0
        self._cv = threading.Condition()

    # -- commands ---------------------------------------------------------------------------

    def load(self, study: str, workspace: str, name: str, parquet: bytes) -> dict:
        _check_id(study, "study")
        _check_id(workspace, "workspace")
        _check_name(name)
        try:
            with self._held(study) as s:
                return self._load(s, workspace, name, parquet)
        except Unavailable as exc:
            return _unavailable(exc)
        except _Lost as exc:
            return exc.reply()

    def exec(
        self,
        study: str,
        workspace: str,
        code: str,
        *,
        allowed: frozenset[str] = frozenset(),
        seconds: float | None = None,
    ) -> dict:
        return self._command("exec", study, workspace, None, code, allowed, seconds)

    def step(
        self,
        study: str,
        workspace: str,
        name: str,
        code: str,
        *,
        allowed: frozenset[str] = frozenset(),
        seconds: float | None = None,
    ) -> dict:
        _check_name(name)
        return self._command("step", study, workspace, name, code, allowed, seconds)

    def digest(self, study: str, workspace: str, name: str) -> dict:
        _check_id(study, "study")
        _check_id(workspace, "workspace")
        _check_name(name)
        try:
            with self._held(study) as s:
                reply = self._ask(s, {"op": "digest", "ws": workspace, "name": name}, self.seconds)
        except Unavailable as exc:
            return _unavailable(exc)
        except _Lost as exc:
            return exc.reply()
        digest = _digest(reply)
        if not reply.get("ok") or digest is None:
            return {"status": "failed", "error": "no such table"}
        return {"status": "ok", "digest": digest}

    def reset(self, study: str, workspace: str) -> dict:
        _check_id(study, "study")
        _check_id(workspace, "workspace")
        try:
            with self._held(study) as s:
                self._ask(s, {"op": "reset", "ws": workspace}, self.seconds)
                s.log.append({"op": "reset", "workspace": workspace})
                for key in [k for k in s.tables if k[0] == workspace]:
                    del s.tables[key]
                return {"status": "ok"}
        except Unavailable as exc:
            return _unavailable(exc)
        except _Lost as exc:
            return exc.reply()

    def log(self, study: str) -> list[dict]:
        """The study's log: its loads, resets and runs, in order, as JSON-ready entries."""
        _check_id(study, "study")
        with self._cv:
            s = self._studies.get(study)
        if s is None:
            return []
        with s.lock:
            return json.loads(json.dumps(s.log))

    def replay(self, study: str, entries: list[Mapping[str, Any]]) -> dict:
        """Run ``entries`` (a log of ``study``) in a new kernel and compare every hash.

        Answers ``ok`` when every load gives its digest and every run its output hash (and a step
        its table digest), else ``diverged`` with the index and the entry of the first that does
        not. A run that timed out is skipped, as it was in the study."""
        _check_id(study, "study")
        with self._cv:
            s = self._studies.get(study)
        blobs: dict[str, bytes] = {}
        if s is not None:
            with s.lock:
                blobs = dict(s.blobs)
        try:
            with self._slot() as kernel:
                return self._replay(kernel, entries, blobs)
        except Unavailable as exc:
            return _unavailable(exc)

    def sweep(self) -> int:
        """Stop each kernel unused for ``idle_seconds``; its state stays in the log."""
        stopped = 0
        with self._cv:
            now = self.clock()
            for s in self._studies.values():
                if s.kernel is not None and not s.busy and now - s.used >= self.idle_seconds:
                    self._stop(s)
                    stopped += 1
            self._cv.notify_all()
        return stopped

    def close(self) -> None:
        with self._cv:
            for s in self._studies.values():
                if s.kernel is not None:
                    self._stop(s)

    # -- inside -----------------------------------------------------------------------------

    def _command(
        self,
        op: Literal["exec", "step"],
        study: str,
        workspace: str,
        name: str | None,
        code: str,
        allowed: frozenset[str],
        seconds: float | None,
    ) -> dict:
        _check_id(study, "study")
        _check_id(workspace, "workspace")
        if not isinstance(code, str):
            raise ValueError("code must be text")
        limit = self.seconds if seconds is None else float(seconds)
        if not 0 < limit <= MAX_SECONDS:
            raise ValueError(f"seconds must be above 0 and at most {MAX_SECONDS:g}")
        allowed = frozenset(word for word in allowed if isinstance(word, str))
        try:
            with self._held(study) as s:
                return self._execute(s, op, workspace, name, code, allowed, limit)
        except Unavailable as exc:
            return _unavailable(exc)

    def _execute(
        self,
        s: _Study,
        op: Literal["exec", "step"],
        workspace: str,
        name: str | None,
        code: str,
        allowed: frozenset[str],
        seconds: float,
    ) -> dict:
        tables = {n: d for (ws, n), d in s.tables.items() if ws == workspace}
        run = {
            "op": op,
            "workspace": workspace,
            "code": code,
            "tables": tables,
            "image": s.image,
            "versions": dict(s.versions),
            "seed": len(s.log),
            "seconds": seconds,
            "table": name,
        }
        request = {"op": op, "ws": workspace, "code": code, "seed": run["seed"]}
        if name is not None:
            request["name"] = name
        try:
            reply = self._ask(s, request, seconds)
        except _Lost as exc:
            found, reason = Run(**run, status=exc.kind, error=exc.kind), None
        else:
            found, reason = self._judge(run, reply, allowed)
        if found.digest is not None:
            s.tables[(workspace, name)] = found.digest
        s.log.append(found.to_dict())
        answer = {"status": found.status, "outputs": found.outputs, "run": found.to_dict()}
        if reason is not None:
            answer["reason"] = reason
        if found.digest is not None:
            answer["digest"] = found.digest
        if found.error is not None:
            answer["error"], answer["line"] = found.error, found.line
        return answer

    def _judge(
        self, run: dict, reply: Mapping[str, Any], allowed: frozenset[str]
    ) -> tuple[Run, str | None]:
        """The run a kernel reply makes, and the reason when its outputs are withheld."""
        if not reply.get("ok"):
            return Run(**run, status="failed", **_error(reply)), None
        outputs = reply.get("outputs")
        digest = _digest(reply) if run["op"] == "step" else None
        if not isinstance(outputs, dict) or (run["op"] == "step" and digest is None):
            return Run(**run, status="failed", error="no result"), None
        try:
            size = len(json.dumps(outputs, allow_nan=False))
        except ValueError:
            return Run(**run, status="failed", error="no result"), None
        if size > OUTPUT_BYTES:
            return Run(**run, status="failed", error="output_too_large"), None
        hashed = output_hash(outputs)
        try:
            shown = self.disclosure.check(outputs, allowed=allowed)
        except Withheld as exc:
            return Run(**run, status="withheld", output_hash=hashed, digest=digest), exc.reason
        return Run(**run, status="ok", outputs=shown, output_hash=hashed, digest=digest), None

    def _load(self, s: _Study, workspace: str, name: str, parquet: bytes) -> dict:
        request = {
            "op": "load",
            "ws": workspace,
            "name": name,
            "parquet": base64.b64encode(parquet).decode("ascii"),
        }
        reply = self._ask(s, request, self.seconds)
        digest, n = _digest(reply), reply.get("n")
        if not reply.get("ok") or digest is None:
            return {"status": "failed", "error": "not a Parquet table"}
        s.blobs[digest] = parquet
        s.tables[(workspace, name)] = digest
        s.log.append({"op": "load", "workspace": workspace, "name": name, "digest": digest})
        return {"status": "ok", "digest": digest, "n": n if isinstance(n, int) else None}

    def _ask(self, s: _Study, request: dict, seconds: float) -> dict:
        """The kernel's reply; a lost kernel is stopped and ``_Lost`` raised."""
        try:
            return s.kernel.ask(request, seconds)
        except _Lost:
            with self._cv:
                self._stop(s)
            raise

    @contextlib.contextmanager
    def _held(self, study: str) -> Iterator[_Study]:
        """The study, its lock held and its kernel running (restored from its log if needed)."""
        with self._cv:
            s = self._studies.setdefault(study, _Study())
        with s.lock:
            with self._cv:
                s.busy = True
            try:
                if s.kernel is None:
                    self._reserve()
                    try:
                        kernel, image = self.launcher.start(f"logos-kernel-{uuid.uuid4().hex[:12]}")
                        s.versions = _hello(kernel)
                    except BaseException:
                        with self._cv:
                            self._running -= 1
                            self._cv.notify_all()
                        raise
                    s.kernel, s.image = kernel, image
                    self._restore(s)
                yield s
            finally:
                with self._cv:
                    s.busy = False
                    s.used = self.clock()
                    self._cv.notify_all()

    @contextlib.contextmanager
    def _slot(self) -> Iterator[KernelProcess]:
        """A fresh kernel outside any study, stopped at the end."""
        self._reserve()
        kernel = None
        try:
            kernel, _ = self.launcher.start(f"logos-kernel-{uuid.uuid4().hex[:12]}")
            _hello(kernel)
            yield kernel
        finally:
            if kernel is not None:
                kernel.stop()
            with self._cv:
                self._running -= 1
                self._cv.notify_all()

    def _reserve(self) -> None:
        """Take a kernel slot: free the idle kernel used longest ago, or wait for one."""
        deadline = time.monotonic() + self.queue_seconds
        with self._cv:
            while self._running >= self.max_kernels:
                idle = [x for x in self._studies.values() if x.kernel is not None and not x.busy]
                if idle:
                    self._stop(min(idle, key=lambda x: x.used))
                    continue
                left = deadline - time.monotonic()
                if left <= 0:
                    raise Unavailable("every kernel stayed busy")
                self._cv.wait(left)
            self._running += 1

    def _stop(self, s: _Study) -> None:
        """Stop the study's kernel; the caller holds ``_cv``."""
        if s.kernel is None:
            return
        kernel, s.kernel = s.kernel, None
        kernel.stop()
        self._running -= 1

    def _restore(self, s: _Study) -> None:
        """Bring a new kernel to the state of the study's log; a run that timed out is skipped."""
        for entry in s.log:
            request = _request(entry, s.blobs)
            if request is None:
                continue
            seconds = float(entry.get("seconds") or self.seconds)
            try:
                s.kernel.ask(request, seconds)
            except _Lost as exc:
                with self._cv:
                    self._stop(s)
                raise Unavailable("the kernel could not be restored from its log") from exc

    def _replay(
        self, kernel: KernelProcess, entries: list[Mapping[str, Any]], blobs: dict[str, bytes]
    ) -> dict:
        tables: dict[tuple[str, str], str] = {}
        checked = 0
        for index, entry in enumerate(entries):

            def diverged(reason: str, index: int = index, entry: Any = entry) -> dict:
                shown = dict(entry) if isinstance(entry, Mapping) else None
                return {"status": "diverged", "index": index, "entry": shown, "reason": reason}

            if not isinstance(entry, Mapping) or entry.get("op") not in ("load", "reset", *_RUNS):
                return diverged("not a log entry")
            if entry["op"] in _RUNS and entry.get("status") == "timeout":
                continue
            if entry["op"] == "load" and entry.get("digest") not in blobs:
                return diverged("the table of this load is not held by the host")
            try:
                request = _request(entry, blobs)
                seconds = float(entry.get("seconds") or self.seconds)
            except (KeyError, TypeError, ValueError):
                return diverged("not a log entry")
            try:
                reply = kernel.ask(request, seconds)
            except _Lost as exc:
                return diverged(exc.kind)
            workspace = str(entry.get("workspace"))
            if entry["op"] == "load":
                if reply.get("digest") != entry["digest"]:
                    return diverged("table digest")
                tables[(workspace, str(entry["name"]))] = entry["digest"]
            elif entry["op"] == "reset":
                tables = {k: v for k, v in tables.items() if k[0] != workspace}
            else:
                now = {n: d for (ws, n), d in tables.items() if ws == workspace}
                if now != entry.get("tables"):
                    return diverged("input tables")
                if not reply.get("ok"):
                    if entry.get("status") != "failed":
                        return diverged("status")
                    checked += 1
                    continue
                try:
                    hashed = output_hash(reply.get("outputs"))
                except ValueError:
                    hashed = None
                if entry.get("status") == "failed" or hashed != entry.get("output_hash"):
                    return diverged("output hash")
                if entry["op"] == "step":
                    if reply.get("digest") != entry.get("digest"):
                        return diverged("table digest")
                    tables[(workspace, str(entry.get("table")))] = entry["digest"]
                checked += 1
        return {"status": "ok", "runs": checked}


_RUNS = ("exec", "step")


def _request(entry: Mapping[str, Any], blobs: Mapping[str, bytes]) -> dict | None:
    """The kernel request that redoes a log entry; None for a run that timed out."""
    op = entry.get("op")
    workspace = str(entry.get("workspace"))
    if op == "load":
        parquet = blobs[str(entry.get("digest"))]
        return {
            "op": "load",
            "ws": workspace,
            "name": str(entry.get("name")),
            "parquet": base64.b64encode(parquet).decode("ascii"),
        }
    if op == "reset":
        return {"op": "reset", "ws": workspace}
    if entry.get("status") == "timeout":
        return None
    request = {"op": op, "ws": workspace, "code": str(entry.get("code")), "seed": entry["seed"]}
    if op == "step":
        request["name"] = str(entry.get("table"))
    return request


def _digest(reply: Mapping[str, Any]) -> str | None:
    """The table digest of a kernel reply, when it is one (a hash, never other text)."""
    digest = reply.get("digest")
    return digest if isinstance(digest, str) and _HEX.fullmatch(digest) else None


def _error(reply: Mapping[str, Any]) -> dict:
    """The kernel's error, read as untrusted: a builtin exception's name and a line number."""
    name = reply.get("error")
    line = reply.get("line")
    if name not in _ERRORS and name != "output_too_large":
        name = "Exception"
    if not isinstance(line, int) or isinstance(line, bool):
        line = None
    return {"error": name, "line": line}


def _hello(kernel: KernelProcess) -> dict[str, str]:
    try:
        reply = kernel.receive("hello", START_SECONDS)
    except _Lost as exc:
        kernel.stop()
        raise Unavailable("the kernel did not start") from exc
    found = reply.get("versions")
    if not isinstance(found, dict):
        return {}
    return {str(k): str(v) for k, v in found.items()}


# -- HTTP ---------------------------------------------------------------------------------------


def _call(host: KernelHost, op: str, body: Mapping[str, Any]) -> Any:
    words = body.get("allowed") or []
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        raise ValueError("allowed must be a list of strings")
    allowed = frozenset(words)
    if op == "load":
        parquet = base64.b64decode(str(body.get("parquet", "")), validate=True)
        return host.load(body.get("study"), body.get("workspace"), body.get("name"), parquet)
    if op == "exec":
        return host.exec(
            body.get("study"),
            body.get("workspace"),
            body.get("code"),
            allowed=allowed,
            seconds=body.get("seconds"),
        )
    if op == "step":
        return host.step(
            body.get("study"),
            body.get("workspace"),
            body.get("name"),
            body.get("code"),
            allowed=allowed,
            seconds=body.get("seconds"),
        )
    if op == "digest":
        return host.digest(body.get("study"), body.get("workspace"), body.get("name"))
    if op == "reset":
        return host.reset(body.get("study"), body.get("workspace"))
    if op == "log":
        return {"status": "ok", "entries": host.log(body.get("study"))}
    entries = body.get("entries")
    if not isinstance(entries, list):
        raise ValueError("entries must be a list")
    return host.replay(body.get("study"), entries)


def serve(
    host: KernelHost, key: str, address: tuple[str, int], max_body: int = 512 * 1024 * 1024
) -> ThreadingHTTPServer:
    """An HTTP server for ``host`` (not yet serving: call ``serve_forever``)."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
            op = self.path.strip("/")
            if op not in OPS:
                return self._send(404, {"detail": "not found"})
            given = self.headers.get(SERVICE_KEY_HEADER, "").encode("utf-8")
            if not hmac.compare_digest(given, key.encode("utf-8")):
                return self._send(401, {"detail": "a valid service key is required"})
            try:
                size = int(self.headers.get("content-length", "0"))
            except ValueError:
                return self._send(400, {"detail": "bad content-length"})
            if size > max_body:
                return self._send(413, {"detail": "the body is too large"})
            try:
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("the body must be an object")
                found = _call(host, op, body)
            except (ValueError, TypeError) as exc:
                return self._send(400, {"detail": str(exc)})
            return self._send(200, found)

        def _send(self, status: int, payload: Any) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - its signature
            pass

    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    env = os.environ
    key = env.get("KERNEL_HOST_KEY")
    if not key:
        raise SystemExit("set KERNEL_HOST_KEY before starting the kernel host")
    host = KernelHost(
        DockerKernel(
            image=env.get("KERNEL_HOST_IMAGE") or KERNEL_IMAGE,
            runtime=env.get("KERNEL_HOST_RUNTIME") or None,
            memory=env.get("KERNEL_HOST_MEMORY") or DEFAULT_MEMORY,
            cpus=env.get("KERNEL_HOST_CPUS") or DEFAULT_CPUS,
            tmpfs=env.get("KERNEL_HOST_TMPFS") or DEFAULT_TMPFS,
        ),
        seconds=float(env.get("KERNEL_HOST_SECONDS") or DEFAULT_SECONDS),
        max_kernels=int(env.get("KERNEL_HOST_MAX_KERNELS") or MAX_KERNELS),
        idle_seconds=float(env.get("KERNEL_HOST_IDLE_SECONDS") or IDLE_SECONDS),
        queue_seconds=float(env.get("KERNEL_HOST_QUEUE_SECONDS") or QUEUE_SECONDS),
    )
    address = (env.get("KERNEL_HOST_HOST") or "0.0.0.0", int(env.get("KERNEL_HOST_PORT") or 8080))
    server = serve(host, key, address)

    def sweep() -> None:
        while True:
            time.sleep(60)
            host.sweep()

    threading.Thread(target=sweep, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        host.close()


if __name__ == "__main__":
    main()
