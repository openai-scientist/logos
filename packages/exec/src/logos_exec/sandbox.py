"""Run an analysis bundle in isolation.

``Sandbox.run`` takes the bundle's code, its input frame as Parquet bytes and the limits of the
run, and gives back the harness result or a ``SandboxError``. The Docker backend starts one
container per call: no network, a read-only root, a non-root user, no capability, no new
privilege, capped memory, processes, files and scratch space, and a wall-clock limit. No host
folder is mounted: the inputs go in as a tar on stdin and the result comes back on stdout. A host
without Docker gives ``sandbox_unavailable``; a bundle never runs without isolation."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tarfile
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

DEFAULT_IMAGE = "logos-sandbox:latest"
DEFAULT_MEMORY = "1g"
DEFAULT_CPUS = "1"
DEFAULT_TMPFS = "64m"
RESULT_BYTES = 1024 * 1024
#: The members of the input tar, in this order: ``params.json`` first, so a reader of the stream
#: knows the limits of the run before the frame arrives.
INPUTS = ("params.json", "bundle.py", "input.parquet")
_CHUNK = 64 * 1024
#: Docker's own exit code for a failure of the CLI or the daemon, not of the container.
_DOCKER_FAILED = 125


@dataclass(frozen=True)
class Control:
    """The negative control the harness runs: ``k`` permutations of the exposure columns."""

    exposure: list[str]
    k: int
    seed: int
    alpha: float


DEFAULT_OVERLAP_BOUNDS = (0.05, 0.95)


@dataclass(frozen=True)
class Search:
    """The k-fold scoring the harness runs in place of ``analyze``."""

    folds: int
    seed: int
    outcome: str
    exposure: str | None = None
    #: A held-out exposure probability outside these bounds lacks overlap. The one default; the
    #: locked selection rule sets it per search.
    overlap_bounds: tuple[float, float] = DEFAULT_OVERLAP_BOUNDS


@dataclass(frozen=True)
class Limits:
    seconds: float
    control: Control | None = None
    search: Search | None = None


@dataclass(frozen=True)
class SandboxError:
    kind: Literal["sandbox_unavailable", "timeout", "failed"]
    detail: str = ""


class Sandbox(Protocol):
    def run(self, code: str, parquet: bytes, limits: Limits) -> dict | SandboxError: ...


@dataclass(frozen=True)
class DockerSandbox:
    image: str = DEFAULT_IMAGE
    runtime: str | None = None  # "runsc" runs the container under gVisor
    memory: str = DEFAULT_MEMORY
    cpus: str = DEFAULT_CPUS
    tmpfs: str = DEFAULT_TMPFS

    def command(self, name: str) -> list[str]:
        """The ``docker run`` command line of one container."""
        argv = [
            "docker",
            "run",
            "-i",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={self.tmpfs}",
            "--user",
            "65534:65534",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "128",
            "--ulimit",
            "nofile=256:256",
            "--memory",
            self.memory,
            "--memory-swap",
            self.memory,
            "--cpus",
            self.cpus,
        ]
        if self.runtime:
            argv += ["--runtime", self.runtime]
        argv.append(self.image)
        return argv

    def run(self, code: str, parquet: bytes, limits: Limits) -> dict | SandboxError:
        return self.run_tar(iter([inputs(code, parquet, limits)]), limits.seconds)

    def run_tar(self, chunks: Iterator[bytes], seconds: float) -> dict | SandboxError:
        """Run the input tar that ``chunks`` yields, streamed into the container's stdin.

        ``chunks`` is always read to its end. When it raises, its source gave up: the container
        is removed before its stdin closes, so the harness never runs on part of the input."""
        name = f"logos-sandbox-{uuid.uuid4().hex[:12]}"
        try:
            process = subprocess.Popen(
                self.command(name),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            _discard(chunks)
            return SandboxError("sandbox_unavailable", "the docker command is not installed")
        out = bytearray()
        threads = [
            threading.Thread(target=_feed, args=(process, chunks, name)),
            threading.Thread(target=_drain, args=(process, out)),
        ]
        for thread in threads:
            thread.daemon = True
            thread.start()
        try:
            returncode = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            _remove(name)
            process.kill()
            process.wait()
            return SandboxError("timeout")
        for thread in threads:
            thread.join(timeout=10)
        if returncode == _DOCKER_FAILED:
            return SandboxError("sandbox_unavailable", "docker could not start the container")
        return read_result(bytes(out))


def params(limits: Limits) -> dict:
    """The content of ``params.json``: the seconds of the run and its negative control, and the
    k-fold search only when the run is one."""
    control = None
    if limits.control is not None:
        c = limits.control
        control = {"exposure": c.exposure, "k": c.k, "seed": c.seed, "alpha": c.alpha}
    found: dict = {"seconds": limits.seconds, "control": control}
    if limits.search is not None:
        s = limits.search
        found["search"] = {
            "folds": s.folds,
            "seed": s.seed,
            "outcome": s.outcome,
            "exposure": s.exposure,
            "overlap_bounds": list(s.overlap_bounds),
        }
    return found


def inputs(code: str, parquet: bytes, limits: Limits) -> bytes:
    """The tar the harness reads on stdin, its members in the order of ``INPUTS``."""
    members = {
        "params.json": json.dumps(params(limits)).encode("utf-8"),
        "bundle.py": code.encode("utf-8"),
        "input.parquet": parquet,
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for member in INPUTS:
            data = members[member]
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _remove(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


def _discard(chunks: Iterator[bytes]) -> None:
    with contextlib.suppress(Exception):  # a source that gave up has nothing left to read
        for _ in chunks:
            pass


def _feed(process: subprocess.Popen, chunks: Iterator[bytes], name: str) -> None:
    writing = True
    try:
        for chunk in chunks:
            if writing:
                try:
                    process.stdin.write(chunk)
                except OSError:  # the container ended; keep reading so the source never blocks
                    writing = False
    except Exception:  # the source gave up: the container must not run on part of its input
        _remove(name)
        process.kill()
    finally:
        with contextlib.suppress(OSError):
            process.stdin.close()


def _drain(process: subprocess.Popen, out: bytearray) -> None:
    """Read the container's stdout to its end, keeping at most one byte past the cap."""
    while chunk := process.stdout.read(_CHUNK):
        if len(out) <= RESULT_BYTES:
            out.extend(chunk[: RESULT_BYTES + 1 - len(out)])


def read_result(data: bytes) -> dict | SandboxError:
    """The harness result in ``data``, the container's stdout, read as untrusted."""
    if len(data) > RESULT_BYTES:
        return SandboxError("failed", "the result is too large")
    try:
        result = json.loads(data.decode("utf-8"))
    except ValueError:
        return SandboxError("failed", "the container wrote no result")
    if not isinstance(result, dict):
        return SandboxError("failed", "the container wrote no result")
    return result
