"""The sandbox every Workspace's code runs in: the SDK's Docker client with the network off,
the image, what code may print, and the list of the containers this service opened, so a later
start removes what an earlier one left.

``app.state.workspace_sandbox`` (tests) replaces how the client is made: a callable returning
``(client, options)``, or None for no sandbox.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from agents.sandbox import Manifest
from agents.sandbox.entries import File
from agents.sandbox.errors import ExecTimeoutError, ExecTransportError
from logos_agent import ExecDisclosure

logger = logging.getLogger(__name__)
IMAGE_ENV = "LOGOS_DATA_SANDBOX_IMAGE"
DEFAULT_IMAGE = "logos-data-sandbox:latest"


def disclosure(min_cell: int, *, open_: bool = False) -> ExecDisclosure:
    """What code may print: the rules of the guardrail, with the record's ``min_cell``;
    ``open_``: the Workspace's data may reach the model, so its output comes back as printed."""
    return ExecDisclosure(min_cell=min_cell, open=open_)


def image(found: tuple[Any, Any] | None = None) -> str:
    """The image code ran in, for its record: by its id where ``found`` (``client_and_options``)
    gives one, since a tag moved later would name another image; else the tag asked for."""
    return getattr((found or (None, None))[1], "image", None) or os.environ.get(
        IMAGE_ENV, DEFAULT_IMAGE
    )


def client_and_options(app_state) -> tuple[Any, Any] | None:
    """The SDK's Docker client with the network off, or None when Docker or the image is
    missing. The options name the image by its id, which a tag moved meanwhile does not change."""
    factory = getattr(app_state, "workspace_sandbox", None)
    if factory is not None:
        return factory()
    try:
        from agents.sandbox.sandboxes.docker import (
            DockerSandboxClient,
            DockerSandboxClientOptions,
        )

        import docker

        engine = docker.from_env()
        found = engine.images.get(image()).id
    except Exception:  # no docker package, no daemon or no image: no sandbox
        return None
    return DockerSandboxClient(Limited(engine)), DockerSandboxClientOptions(
        image=found, network_mode="none", labels={KIND_LABEL: "data", BOOT_LABEL: BOOT}
    )


#: What one sandbox container may take of the host: memory (swap included, so none beyond it),
#: CPUs and processes. The agent's own code (a clustering, a mining of rules) ends with an error
#: it can read instead of taking the service down with it.
LIMITS: dict[str, Any] = {
    "mem_limit": "4g",
    "memswap_limit": "4g",
    "nano_cpus": 2_000_000_000,
    "pids_limit": 256,
    # its first process sleeps and ignores a polite stop: without this every close waits for it
    "stop_signal": "SIGKILL",
}


class Limited:
    """A Docker client whose containers are created with ``LIMITS``: the SDK's Docker client
    has no option for them, so they are added where it creates the container."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self.containers = _LimitedContainers(engine.containers)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


class _LimitedContainers:
    def __init__(self, containers: Any) -> None:
        self._containers = containers

    def create(self, **kwargs: Any) -> Any:
        return self._containers.create(**{**kwargs, **LIMITS})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._containers, name)


#: Every data sandbox carries these labels: what it is, and the start of the process that made
#: it (for an operator's ``docker ps --filter label=logos.sandbox=data``).
KIND_LABEL, BOOT_LABEL = "logos.sandbox", "logos.sandbox.boot"
BOOT = uuid.uuid4().hex
#: The file, under the storage root, that lists the container of every data sandbox open now,
#: with the start that made it. The Docker proxy lets no one list containers (no other
#: container may be found through it), so the process keeps its own list.
REGISTRY = "data-sandboxes.json"


class SandboxRegistry:
    """The containers of the data sandboxes this service opened and has not closed, by id, with
    the start of the process that opened each: on disk, so a later start finds what an earlier
    one left. Only an id the creation returned is ever written or deleted."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, str]:
        try:
            return dict(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return {}

    def _write(self, held: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        scratch = self.path.with_suffix(".tmp")
        scratch.write_text(json.dumps(held), encoding="utf-8")
        scratch.replace(self.path)

    def opened(self, container_id: str) -> None:
        with self._lock:
            held = self._read()
            held[container_id] = BOOT
            self._write(held)

    def closed(self, container_id: str) -> None:
        with self._lock:
            held = self._read()
            if held.pop(container_id, None) is not None:
                self._write(held)

    def orphans(self) -> list[str]:
        """The containers an earlier start opened and never closed."""
        return [c for c, boot in self._read().items() if boot != BOOT]


def registry() -> SandboxRegistry:
    root = os.environ.get("STORAGE_LOCAL_ROOT") or tempfile.gettempdir()
    return SandboxRegistry(Path(root) / REGISTRY)


def reap_orphans(engine: Any = None, held: SandboxRegistry | None = None) -> int:
    """Delete the data sandboxes an earlier start of this process left open (its turns' memory
    is gone with it), by the ids the list kept, and return how many went. Without Docker,
    nothing to do."""
    held = held or registry()
    orphans = held.orphans()
    if not orphans:
        return 0
    try:
        import docker

        engine = engine or docker.from_env()
    except Exception:  # no docker package or no daemon: nothing can be removed now
        return 0
    reaped = 0
    for container_id in orphans:
        try:
            engine.containers.get(container_id).remove(force=True)
            reaped += 1
        except Exception as exc:  # noqa: BLE001 - gone already, or it will not go
            logger.warning("sandbox reap failed: %s", type(exc).__name__)
        held.closed(container_id)
    return reaped


@asynccontextmanager
async def _session(found: tuple[Any, Any], files: dict[str, bytes]):
    """One session of the sandbox ``found`` (``client_and_options``) with ``files``, its container
    on the registry's list while it lives, deleted after."""
    client, options = found
    session = await client.create(
        manifest=Manifest(entries={n: File(content=d) for n, d in files.items()}), options=options
    )
    container = getattr(getattr(session, "state", None), "container_id", None)
    if container:
        registry().opened(str(container))
    try:
        async with session:
            yield session
    finally:
        try:
            await client.delete(session)
            if container:
                registry().closed(str(container))
        except Exception:  # noqa: BLE001 - left behind, the next start reaps it from the list
            pass


@asynccontextmanager
async def opened(found: tuple[Any, Any], files: dict[str, bytes]):
    """``_session``, once more when Docker's exec stream lost a reply while the files were copied
    in: nothing ran yet. A reply lost by a command is raised: it may have run."""
    for last in (False, True):
        started = False
        try:
            async with _session(found, files) as session:
                started = True
                yield session
                return
        except ExecTransportError:
            if started or last:
                raise


async def run_code(
    found: tuple[Any, Any], files: dict[str, bytes], script: str, timeout: int
) -> str:
    """What running ``script`` (one of ``files``) printed, in the words of the shell tool
    (``logos_agent.sandbox.judge`` reads them); with no exit code when it did not end in time."""
    async with opened(found, files) as session:
        try:
            done = await session.exec(f"python3 {script}", timeout=timeout)
        except ExecTimeoutError:
            return ""
    printed = "\n".join(
        part.decode("utf-8", "replace") if isinstance(part, bytes) else str(part or "")
        for part in (done.stderr, done.stdout)
    )
    return f"Process exited with code {done.exit_code}\nOutput:\n{printed}"
