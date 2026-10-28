"""Run an analysis bundle in isolation.

``Sandbox.run`` takes the bundle's code, its input frame as Parquet bytes and the limits of the
run, and gives back the harness result or a ``SandboxError``. The Docker backend starts one
container per call: no network, a read-only root, a non-root user, no capability, and a wall-clock
limit. A host without Docker gives ``sandbox_unavailable``; a bundle never runs without
isolation."""

from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

DEFAULT_IMAGE = "logos-sandbox:latest"
DEFAULT_MEMORY = "1g"
DEFAULT_CPUS = "1"
_RESULT_BYTES = 1024 * 1024
#: Docker's own exit code for a failure of the CLI or the daemon, not of the container.
_DOCKER_FAILED = 125


@dataclass(frozen=True)
class Control:
    """The negative control the harness runs: ``k`` permutations of the exposure columns."""

    exposure: list[str]
    k: int
    seed: int
    alpha: float


@dataclass(frozen=True)
class Limits:
    seconds: float
    control: Control | None = None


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

    def command(self, name: str, work: Path, out: Path) -> list[str]:
        """The ``docker run`` command line of one container."""
        argv = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp",
            "--user",
            "65534:65534",
            "--cap-drop",
            "ALL",
            "--pids-limit",
            "128",
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
        ]
        if self.runtime:
            argv += ["--runtime", self.runtime]
        argv += [
            "--mount",
            f"type=bind,source={work},target=/work,readonly",
            "--mount",
            f"type=bind,source={out},target=/out",
            self.image,
        ]
        return argv

    def run(self, code: str, parquet: bytes, limits: Limits) -> dict | SandboxError:
        name = f"logos-sandbox-{uuid.uuid4().hex[:12]}"
        with tempfile.TemporaryDirectory(prefix="logos-sandbox-") as root:
            work, out = Path(root, "work"), Path(root, "out")
            work.mkdir()
            out.mkdir()
            out.chmod(0o777)  # the container's user is not the runner's
            (work / "bundle.py").write_text(code, encoding="utf-8")
            (work / "input.parquet").write_bytes(parquet)
            control = None
            if limits.control is not None:
                c = limits.control
                control = {"exposure": c.exposure, "k": c.k, "seed": c.seed, "alpha": c.alpha}
            (work / "params.json").write_text(json.dumps({"control": control}), encoding="utf-8")
            try:
                done = subprocess.run(
                    self.command(name, work, out),
                    capture_output=True,
                    timeout=limits.seconds,
                    check=False,
                )
            except FileNotFoundError:
                return SandboxError("sandbox_unavailable", "the docker command is not installed")
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
                return SandboxError("timeout")
            if done.returncode == _DOCKER_FAILED:
                return SandboxError("sandbox_unavailable", "docker could not start the container")
            return _read_result(out / "result.json")


def _read_result(path: Path) -> dict | SandboxError:
    try:
        if path.stat().st_size > _RESULT_BYTES:
            return SandboxError("failed", "the result is too large")
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return SandboxError("failed", "the container wrote no result")
    if not isinstance(result, dict):
        return SandboxError("failed", "the container wrote no result")
    return result
