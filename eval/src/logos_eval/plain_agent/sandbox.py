"""Where the plain agent's code runs: the platform's data sandbox image, network off, the same
limits, the agent's folder mounted at ``/workspace``. Each run says which image ran it, by digest.

``LocalSandbox`` runs the code with this Python instead: for checks that call no model and need no
Docker. A run made with it says so, and is never a paired run."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_eval import tables

Json = dict[str, Any]
#: the platform's image and its setting (services/management/.../workspace/sandbox.py)
IMAGE_ENV = "LOGOS_DATA_SANDBOX_IMAGE"
DEFAULT_IMAGE = "logos-data-sandbox:latest"
#: the platform's limits for one sandbox container (workspace/sandbox.py LIMITS)
LIMITS = {"memory": "4g", "memory-swap": "4g", "cpus": "2", "pids-limit": "256"}
#: what pins the libraries of the image, and those of the platform
DOCKERFILE = (
    tables.ROOT / "services" / "management" / "src" / "management" / "workspace" / "data"
    / "sandbox_image" / "Dockerfile"
)  # fmt: skip
LOCKFILE = tables.ROOT / "uv.lock"


@dataclass
class Ran:
    exit_code: int | None  # None: it did not end in time
    stdout: str
    stderr: str
    seconds: float


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def versions() -> Json:
    """The files that pin the libraries: the image's Dockerfile and the platform's lockfile."""
    return {"dockerfile_sha256": _sha(DOCKERFILE), "uv_lock_sha256": _sha(LOCKFILE)}


class DockerSandbox:
    kind = "docker"

    def __init__(self, image: str | None = None) -> None:
        self.image = image or os.environ.get(IMAGE_ENV) or DEFAULT_IMAGE
        found = subprocess.run(
            ["docker", "image", "inspect", self.image, "--format",
             "{{.Id}}|{{json .RepoDigests}}"],
            capture_output=True, text=True,
        )  # fmt: skip
        if found.returncode:
            raise RuntimeError(
                f"no image {self.image}: build it as its Dockerfile says ({DOCKERFILE.name}), "
                f"or set {IMAGE_ENV}"
            )
        self.digest, _, repo = found.stdout.strip().partition("|")
        self.repo_digests = json.loads(repo or "[]") or []
        self.names: list[str] = []  # of every container started here

    def about(self) -> Json:
        return {"kind": self.kind, "image": self.image, "digest": self.digest,
                "repo_digests": self.repo_digests, "network": "none", "limits": LIMITS,
                **versions()}  # fmt: skip

    def run(self, folder: Path, script: str, timeout: float) -> Ran:
        name = f"logos-plain-agent-{secrets.token_hex(4)}"
        self.names.append(name)
        for path in [folder, *folder.rglob("*")]:  # the image runs as nobody (65534)
            if path.is_dir():
                path.chmod(0o777)
        command = [
            "docker", "run", "--rm", "--name", name, "--network", "none",
            *[f"--{k}={v}" for k, v in LIMITS.items()],
            "--label", "logos.sandbox=plain_agent",
            "--mount", f"type=bind,source={folder.resolve()},target=/workspace",
            "-w", "/workspace", self.digest, "python3", script,
        ]  # fmt: skip
        began = time.monotonic()
        try:
            done = subprocess.run(command, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as late:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)  # our own only
            return Ran(None, _text(late.stdout), _text(late.stderr), time.monotonic() - began)
        return Ran(done.returncode, _text(done.stdout), _text(done.stderr),
                   time.monotonic() - began)  # fmt: skip


class LocalSandbox:
    """This Python, in the agent's folder: not the platform's image."""

    kind = "local"

    def __init__(self) -> None:
        self.image = f"local python {sys.version.split()[0]}"
        self.digest = "local:" + hashlib.sha256(sys.executable.encode()).hexdigest()[:16]

    def about(self) -> Json:
        return {"kind": self.kind, "image": self.image, "digest": self.digest,
                "repo_digests": [], "network": "not closed", "limits": None,
                **versions()}  # fmt: skip

    def run(self, folder: Path, script: str, timeout: float) -> Ran:
        began = time.monotonic()
        env = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
        try:
            done = subprocess.run([sys.executable, "-I", script], cwd=folder, capture_output=True,
                                  timeout=timeout, env=env)  # fmt: skip
        except subprocess.TimeoutExpired as late:
            return Ran(None, _text(late.stdout), _text(late.stderr), time.monotonic() - began)
        return Ran(done.returncode, _text(done.stdout), _text(done.stderr),
                   time.monotonic() - began)  # fmt: skip


def _text(data: bytes | str | None) -> str:
    if data is None:
        return ""
    return data if isinstance(data, str) else data.decode("utf-8", "replace")
