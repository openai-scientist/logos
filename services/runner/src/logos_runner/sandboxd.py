"""sandboxd: the one process that holds the docker socket and starts sandbox containers.

The runner never holds the socket. It sends a bundle here: ``POST /run`` with the service key
and, as the body, the input tar itself (``application/x-tar``: ``params.json``, ``bundle.py``,
``input.parquet``, in that order). sandboxd checks the key before it reads the body, runs up to
``slots`` bundles at once (a run past that waits for a slot, up to ``queue_seconds``, then gets
429), and streams the body into the container's stdin as it arrives: it holds no copy of the
frame. On the way it counts the bytes against the cap and reads the tar's
headers: exactly the three members in order, then only padding, and a valid ``params.json``,
which must be complete before a container starts. A body that breaks either removes the container
and gets 413 or 422. The image, the runtime, the memory (which must hold the frame) and every
container flag come from sandboxd's own settings, never from a request.

``HttpSandbox`` is the runner's side: it implements ``Sandbox`` over this route. A sandboxd that
stayed full for the whole wait (429) is asked again a bounded number of times; that, and any
error of the transport, ends as ``sandbox_unavailable``. The firewall stays in the runner, after
this call."""

from __future__ import annotations

import asyncio
import functools
import hmac
import json
import os
import queue
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from logos_analysis.sandbox import (
    DEFAULT_CPUS,
    DEFAULT_IMAGE,
    DEFAULT_MEMORY,
    DEFAULT_TMPFS,
    INPUTS,
    RESULT_BYTES,
    DockerSandbox,
    Limits,
    SandboxError,
    inputs,
)
from logos_contract.paths import SERVICE_KEY_HEADER

RUN_PATH = "/run"
TAR_TYPE = "application/x-tar"
_KINDS = ("sandbox_unavailable", "timeout", "failed")
#: Time the transport allows past the bundle's own limit, for starting and removing a container.
_GRACE_SECONDS = 60.0
#: How long sandboxd holds a run for a free slot before it answers 429 (its default setting);
#: ``HttpSandbox`` allows this much more before it gives up on the answer.
QUEUE_SECONDS = 300.0
_HEADER = SERVICE_KEY_HEADER.lower().encode("latin-1")
_BLOCK = 512
_PARAMS_BYTES = 64 * 1024
#: How many times ``HttpSandbox`` sends a run to a busy sandboxd, in all.
BUSY_TRIES = 3


class SettingsError(Exception):
    """A required environment variable is missing."""


@dataclass(frozen=True)
class SandboxdSettings:
    key: str = field(repr=False)
    image: str = DEFAULT_IMAGE
    runtime: str | None = None  # "runsc" runs each bundle under gVisor
    memory: str = DEFAULT_MEMORY
    cpus: str = DEFAULT_CPUS
    tmpfs: str = DEFAULT_TMPFS
    max_body_bytes: int = 256 * 1024 * 1024
    max_seconds: float = 3600.0
    host: str = "0.0.0.0"
    port: int = 8080
    #: Bundles that run at once; each container holds ``memory``, so slots x memory must fit.
    slots: int = 4
    queue_seconds: float = QUEUE_SECONDS

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> SandboxdSettings:
        env = os.environ if environ is None else environ
        if not env.get("SANDBOXD_KEY"):
            raise SettingsError("set SANDBOXD_KEY before starting sandboxd")
        slots = int(env.get("SANDBOXD_SLOTS") or cls.slots)
        if slots < 1:
            raise SettingsError("SANDBOXD_SLOTS must be at least 1")
        return cls(
            key=env["SANDBOXD_KEY"],
            image=env.get("SANDBOXD_IMAGE") or DEFAULT_IMAGE,
            runtime=env.get("SANDBOXD_RUNTIME") or None,
            memory=env.get("SANDBOXD_MEMORY") or DEFAULT_MEMORY,
            cpus=env.get("SANDBOXD_CPUS") or DEFAULT_CPUS,
            tmpfs=env.get("SANDBOXD_TMPFS") or DEFAULT_TMPFS,
            max_body_bytes=int(env.get("SANDBOXD_MAX_BODY_BYTES") or cls.max_body_bytes),
            max_seconds=float(env.get("SANDBOXD_MAX_SECONDS") or cls.max_seconds),
            host=env.get("SANDBOXD_HOST") or cls.host,
            port=int(env.get("SANDBOXD_PORT") or cls.port),
            slots=slots,
            queue_seconds=float(env.get("SANDBOXD_QUEUE_SECONDS") or cls.queue_seconds),
        )


class TarRunner(Protocol):
    """What sandboxd runs an input tar with: ``DockerSandbox.run_tar``."""

    def run_tar(self, chunks: Iterator[bytes], seconds: float) -> dict | SandboxError: ...


class TarCheck:
    """Reads the headers of the input tar as its bytes stream past: exactly the members of
    ``INPUTS``, in order, as regular files, then only zero padding. It keeps ``params.json``,
    capped, and nothing of the other members."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.params = bytearray()
        self.bad = False
        self.ended = False
        self._header = bytearray()
        self._data_left = 0
        self._pad_left = 0

    @property
    def params_ready(self) -> bool:
        """Whether ``params.json`` has arrived whole."""
        return bool(self.names) and not (self.names[-1] == INPUTS[0] and self._data_left)

    @property
    def complete(self) -> bool:
        return self.ended and not self.bad

    def feed(self, chunk: bytes) -> None:
        view = memoryview(chunk)
        while view and not self.bad:
            if self._data_left:
                n = min(self._data_left, len(view))
                if self.names[-1] == INPUTS[0]:
                    self.params += view[:n]
                self._data_left -= n
            elif self._pad_left:
                n = min(self._pad_left, len(view))
                self._pad_left -= n
            elif self.ended:
                self.bad = any(view)
                return
            else:
                n = min(_BLOCK - len(self._header), len(view))
                self._header += view[:n]
                if len(self._header) == _BLOCK:
                    self._read_header(bytes(self._header))
                    self._header.clear()
            view = view[n:]

    def _read_header(self, block: bytes) -> None:
        if block == bytes(_BLOCK):
            self.ended = len(self.names) == len(INPUTS)
            self.bad = not self.ended
            return
        if len(self.names) == len(INPUTS):
            self.bad = True
            return
        name = block[:100].split(b"\0", 1)[0]
        kind = block[156:157]
        prefix = block[345:500].strip(b"\0")
        try:
            size = int(block[124:136].split(b"\0", 1)[0].strip() or b"0", 8)
        except ValueError:
            self.bad = True
            return
        expected = INPUTS[len(self.names)]
        if name != expected.encode("ascii") or kind not in (b"0", b"\0") or prefix:
            self.bad = True
            return
        if expected == INPUTS[0] and size > _PARAMS_BYTES:
            self.bad = True
            return
        self.names.append(expected)
        self._data_left = size
        self._pad_left = -size % _BLOCK


def _valid_control(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {"exposure", "k", "seed", "alpha"}:
        return False
    exposure, alpha = value["exposure"], value["alpha"]
    if not isinstance(exposure, list) or not all(isinstance(c, str) for c in exposure):
        return False
    for number in (value["k"], value["seed"]):
        if not isinstance(number, int) or isinstance(number, bool) or number < 0:
            return False
    return not isinstance(alpha, bool) and isinstance(alpha, int | float) and 0 < alpha < 1


def _valid_search(value: Any) -> bool:
    keys = {"folds", "seed", "outcome", "exposure", "overlap_bounds"}
    if not isinstance(value, dict) or set(value) != keys:
        return False
    bounds = value["overlap_bounds"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        return False
    if not all(isinstance(b, int | float) and not isinstance(b, bool) for b in bounds):
        return False
    if not 0 <= bounds[0] < bounds[1] <= 1:
        return False
    for number in (value["folds"], value["seed"]):
        if not isinstance(number, int) or isinstance(number, bool) or number < 0:
            return False
    if not 2 <= value["folds"] <= 10 or not isinstance(value["outcome"], str):
        return False
    return value["exposure"] is None or isinstance(value["exposure"], str)


def run_seconds(raw: bytes, max_seconds: float) -> float | None:
    """The seconds of a valid ``params.json``; None for anything else."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(data, dict) or not {"seconds", "control"} <= set(data) <= {
        "seconds",
        "control",
        "search",
    }:
        return None
    if "search" in data and not _valid_search(data["search"]):
        return None
    seconds = data["seconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, int | float):
        return None
    if not 0 < seconds <= max_seconds:
        return None
    if data["control"] is not None and not _valid_control(data["control"]):
        return None
    return float(seconds)


class _GaveUp(Exception):
    """sandboxd stopped reading the body: the container must not run."""


_END = object()
_ABORT = object()
_REFUSED = {
    400: "the client left",
    413: "the body is too large",
    422: "not a run request",
}


def _from_queue(chunks: queue.Queue) -> Iterator[bytes]:
    while True:
        item = chunks.get()
        if item is _END:
            return
        if item is _ABORT:
            raise _GaveUp
        yield item


def _reply(found: dict | SandboxError) -> dict:
    if isinstance(found, SandboxError):
        return {"error": {"kind": found.kind, "detail": found.detail}}
    return {"result": found}


class SandboxdApp:
    """The ASGI app of sandboxd: one route, behind the service key and the body cap."""

    def __init__(self, settings: SandboxdSettings, sandbox: TarRunner | None = None) -> None:
        self.settings = settings
        self.sandbox = sandbox or DockerSandbox(
            image=settings.image,
            runtime=settings.runtime,
            memory=settings.memory,
            cpus=settings.cpus,
            tmpfs=settings.tmpfs,
        )
        self._slots = asyncio.Semaphore(settings.slots)
        # One thread holds each running container and others feed its stdin, so the pool never
        # runs short of the second kind while every slot is taken.
        self._pool = ThreadPoolExecutor(max_workers=2 * settings.slots + 2)

    def _thread(self, call: Callable[..., Any], *args: Any) -> asyncio.Future:
        return asyncio.get_running_loop().run_in_executor(
            self._pool, functools.partial(call, *args)
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        status, reply = await self._handle(scope, receive)
        payload = json.dumps(reply).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("latin-1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    async def _handle(self, scope, receive) -> tuple[int, dict]:
        if scope["path"] != RUN_PATH:
            return 404, {"detail": "not found"}
        if scope["method"] != "POST":
            return 405, {"detail": "method not allowed"}
        headers = dict(scope["headers"])
        given = headers.get(_HEADER, b"")
        if not hmac.compare_digest(given, self.settings.key.encode("utf-8")):
            return 401, {"detail": "a valid service key is required"}
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return 400, {"detail": "bad content-length"}
        if declared > self.settings.max_body_bytes:
            return 413, {"detail": _REFUSED[413]}
        try:
            await asyncio.wait_for(self._slots.acquire(), self.settings.queue_seconds)
        except TimeoutError:
            return 429, {"detail": "every slot stayed busy"}
        try:
            status, found = await self._stream(receive)
        finally:
            self._slots.release()
        if status != 200:
            return status, {"detail": _REFUSED[status]}
        return 200, _reply(found)

    async def _stream(self, receive) -> tuple[int, dict | SandboxError | None]:
        """Check the body as it arrives; once ``params.json`` is whole and valid, start the
        container and pass every further byte to it."""
        cap = self.settings.max_body_bytes
        check = TarCheck()
        received = 0
        more = True

        async def next_chunk() -> bytes | int:
            nonlocal received, more
            message = await receive()
            if message["type"] == "http.disconnect":
                return 400
            data = message.get("body", b"")
            more = message.get("more_body", False)
            received += len(data)
            if received > cap:
                return 413
            check.feed(data)
            return 422 if check.bad else data

        held = bytearray()  # the headers and params.json, and the rest of the chunk they end in
        while not check.params_ready:
            if not more:
                return 422, None
            data = await next_chunk()
            if isinstance(data, int):
                return data, None
            held += data
        seconds = run_seconds(bytes(check.params), self.settings.max_seconds)
        if seconds is None:
            return 422, None
        chunks: queue.Queue = queue.Queue(maxsize=8)
        run = self._thread(self.sandbox.run_tar, _from_queue(chunks), seconds)
        await self._thread(chunks.put, bytes(held))
        status = 200
        while more:
            data = await next_chunk()
            if isinstance(data, int):
                status = data
                break
            await self._thread(chunks.put, data)
        if status == 200 and not check.complete:
            status = 422
        await self._thread(chunks.put, _END if status == 200 else _ABORT)
        found = await run
        return status, found


@dataclass(frozen=True)
class HttpSandbox:
    """The runner's ``Sandbox`` over sandboxd's ``POST /run``. sandboxd holds a run for a free
    slot up to ``queue_seconds``; one that still answers 429 is asked again after ``backoff``
    seconds, doubled each time, ``BUSY_TRIES`` times in all."""

    url: str
    key: str = field(repr=False)
    backoff: float = 1.0
    queue_seconds: float = QUEUE_SECONDS
    transport: httpx.BaseTransport | None = field(default=None, repr=False, compare=False)

    def run(self, code: str, parquet: bytes, limits: Limits) -> dict | SandboxError:
        body = inputs(code, parquet, limits)
        headers = {SERVICE_KEY_HEADER: self.key, "content-type": TAR_TYPE}
        target = self.url.rstrip("/") + RUN_PATH
        try:
            with httpx.Client(
                transport=self.transport,
                timeout=limits.seconds + _GRACE_SECONDS + self.queue_seconds,
            ) as client:
                for attempt in range(BUSY_TRIES):
                    if attempt:
                        time.sleep(self.backoff * 2 ** (attempt - 1))
                    response = client.post(target, content=body, headers=headers)
                    if response.status_code != 429:
                        break
        except httpx.HTTPError:
            return SandboxError("sandbox_unavailable", "sandboxd could not be reached")
        if response.status_code == 429:
            return SandboxError("sandbox_unavailable", "sandboxd stayed busy")
        if response.status_code != 200:
            return SandboxError("sandbox_unavailable", f"sandboxd answered {response.status_code}")
        if len(response.content) > 2 * RESULT_BYTES:
            return SandboxError("failed", "the result is too large")
        return _answer(response.content)


def _answer(content: bytes) -> dict | SandboxError:
    """sandboxd's reply, read as untrusted."""
    try:
        reply = json.loads(content)
    except ValueError:
        return SandboxError("failed", "sandboxd sent no result")
    if not isinstance(reply, dict):
        return SandboxError("failed", "sandboxd sent no result")
    error = reply.get("error")
    if isinstance(error, dict):
        kind = error.get("kind")
        return SandboxError(kind if kind in _KINDS else "failed")
    result = reply.get("result")
    if not isinstance(result, dict):
        return SandboxError("failed", "sandboxd sent no result")
    return result


def main() -> None:
    import uvicorn

    settings = SandboxdSettings.from_environment()
    uvicorn.run(SandboxdApp(settings), host=settings.host, port=settings.port, workers=1)


if __name__ == "__main__":
    main()
