"""The platform as a black box: its public API and the event stream of a Workspace.

For one dataset of the key: a new project, each file uploaded (raw, then intake), one Workspace
per file opened from its intake for ``explore``, the platform's checks run on it with no outcome
named (the agent has no tool to run them), an agent session in auto mode, one turn each,
followed on the stream until it is done; the simulated researcher decides what waits. The report
is made of the Findings read back (rejected ones left out) and the questions about versions.
With ``turn=False`` there is no session and no turn: what the checks alone find. A research topic
of the tier ``p60`` is one file, so one Workspace, opened for ``predict_or_test``; the turn tells
the topic's title and design and the documentation. What the agent wrote is kept as
``run.explanation``, for the people who grade it.

``BENCH_PLATFORM_TOKEN`` is the value of the session cookie of a signed-in user,
``BENCH_PLATFORM_ORIGIN`` an origin the platform allows (default: the URL's own),
``BENCH_TURN_TIMEOUT`` the seconds a turn may take (default 1800): a turn past it is cancelled,
the findings it wrote are read as any others and its file is listed in ``run.timed_out``."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from httpx_sse import ServerSentEvent, aconnect_sse

from logos_eval.s1 import mapping, person, tables
from logos_eval.s1.meter import AdapterError, Meter, Turn

COOKIE = "platform_session"
PREFIX = "/api/v1"  # BENCH_PLATFORM_URL is the host, without it

REQUEST = (
    "Hãy hiểu và chẩn đoán bộ dữ liệu này.\n\n"
    "Bộ dữ liệu gồm các file: {files}. Workspace này mở file {file}.\n\n"
    "Tài liệu đi kèm file này ({name}):\n\n{document}"
)
TOPIC = "Đề tài: {title}\nThiết kế thí nghiệm: {design}\n\n"
TOPIC_REQUEST = (
    "Hãy hiểu và chẩn đoán bộ dữ liệu này cho đề tài trên.\n\n"
    "Workspace này mở file {file}.\n\nTài liệu đi kèm file này ({name}):\n\n{document}"
)
REQUEST_LIMIT = 20000  # the longest turn the platform accepts
RECONNECTS = 5  # a dropped event stream is opened again this many times in one turn
SAVED_WAIT = 180.0  # seconds a decision waits for the session to be saved as waiting


TOKENS = ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")


def _new_tokens(usage: dict[str, Any], counted: dict[str, int]) -> dict[str, Any]:
    """What a ``usage`` event adds. One that counts ``requests`` holds the running totals of the
    whole turn, resumes included, so only what is past ``counted`` is new; one without holds its
    own run only."""
    if usage.get("requests") is None:
        return usage
    totals = {name: usage.get(name) or 0 for name in TOKENS}
    new = {name: totals[name] - counted.get(name, 0) for name in TOKENS}
    counted.update(totals)
    return {**usage, **new}


async def _data(response: httpx.Response) -> Any:
    if response.is_error:
        raise httpx.HTTPStatusError(
            f"{response.request.method} {response.request.url.path}: "
            f"{response.status_code} {response.text[:300]}",
            request=response.request,
            response=response,
        )
    return response.json()["data"]


class Platform:
    def __init__(
        self,
        client: httpx.AsyncClient,
        meter: Meter,
        decider: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.client = client
        self.meter = meter
        self.said: list[str] = []  # the answers of the agent, as written
        # who answers the approvals of a turn: S1's researcher unless a bench brings its own
        self.decider = decider or person.decide

    async def get(self, path: str, **params: Any) -> Any:
        return await _data(await self.client.get(f"{PREFIX}{path}", params=params))

    async def post(self, path: str, **body: Any) -> Any:
        return await _data(await self.client.post(f"{PREFIX}{path}", **body))

    async def sign_in(self) -> None:
        token = (await self.get("/auth/csrf-token"))["csrf_token"]
        self.client.headers["X-CSRF-Token"] = token

    async def intake(self, project: str, file: str, path: Path) -> str:
        """Upload one file and return the id of its intake."""
        dataset = await self.post(
            f"/projects/{project}/datasets",
            data={"name": file},
            files={"file": (tables.table_name(file), tables.csv_bytes(path), "text/csv")},
        )
        versions = await self.get(f"/projects/{project}/datasets/{dataset['id']}/versions",
                                  kind="intake")  # fmt: skip
        if not versions:
            raise RuntimeError(f"{file}: the platform made no intake")
        return versions[0]["id"]

    async def cancel(self, session: str) -> None:
        """Stop the running turn of ``session``; it answers once nothing is left running. A turn
        that ended meanwhile is not running: nothing to stop."""
        response = await self.client.post(f"{PREFIX}{session}/cancel")
        if response.status_code != 409:
            await _data(response)

    async def checks(self, workspace: str, version: str) -> None:
        """Run the platform's checks, as the researcher does after opening, and wait for them."""
        job = await self.post(f"{workspace}/data/checks", json={"dataset_version_id": version})
        while job["status"] == "queued":
            await asyncio.sleep(1)
            job = await self.get(f"{workspace}/data/jobs/{job['id']}")
        if job["status"] != "finished":
            raise RuntimeError(f"the checks failed: {job.get('error')}")

    async def decide(self, session: str, decisions: list[dict[str, Any]]) -> None:
        # the session is saved as waiting after the stream says so, with its whole state under the
        # Workspace's lock: ask again until it is, for as long as SAVED_WAIT
        loop = asyncio.get_running_loop()
        start = loop.time()
        while True:
            response = await self.client.post(
                f"{PREFIX}{session}/approvals", json={"decisions": decisions}
            )
            waited = loop.time() - start
            if response.status_code != 409 or waited > SAVED_WAIT:
                self.meter.extra["saved_wait_s"] = max(
                    self.meter.extra.get("saved_wait_s", 0.0), round(waited, 1)
                )
                await _data(response)
                return
            self.meter.extra["retries"] = self.meter.extra.get("retries", 0) + 1
            await asyncio.sleep(0.5)

    async def turn(
        self,
        workspace: str,
        session: str,
        dataset: str,
        text: str,
        asked: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """One turn to its end; returns the approval requests it made, also added to ``asked``
        as they come, so a turn cut short keeps the ones it made."""
        asked = [] if asked is None else asked
        # no read timeout of its own: the turn's deadline bounds the stream
        async with aconnect_sse(
            self.client, "GET", f"{PREFIX}{workspace}/events", timeout=httpx.Timeout(60, read=None)
        ) as stream:
            if stream.response.is_error:
                await stream.response.aread()
                await _data(stream.response)
            turn = self.meter.turn()
            started = await self.post(f"{session}/turns", json={"text": text})
            await self._follow(
                self._resumed(stream, workspace), turn, session, dataset, started["turn_id"], asked
            )
        return asked

    async def _resumed(self, stream, workspace: str) -> AsyncIterator[ServerSentEvent]:
        """The events of ``stream`` and, after a dropped connection, of a new one from the last
        event seen (``Last-Event-ID``), as a browser's EventSource does: the turn goes on."""
        last = None
        async with AsyncExitStack() as held:
            for attempt in range(RECONNECTS + 1):
                try:
                    async for sse in stream.aiter_sse():
                        last = sse.id or last
                        yield sse
                    return
                except (httpx.RemoteProtocolError, httpx.ReadError):
                    if attempt == RECONNECTS or last is None:
                        raise
                    self.meter.extra["reconnects"] = self.meter.extra.get("reconnects", 0) + 1
                stream = await held.enter_async_context(aconnect_sse(
                    self.client, "GET", f"{PREFIX}{workspace}/events",
                    headers={"Last-Event-ID": last}, timeout=httpx.Timeout(60, read=None),
                ))  # fmt: skip
                if stream.response.is_error:
                    await stream.response.aread()
                    await _data(stream.response)

    async def _follow(
        self,
        events: AsyncIterator[ServerSentEvent],
        turn: Turn,
        session: str,
        dataset: str,
        turn_id: str,
        asked: list[dict[str, Any]],
        *,
        counted: dict[str, int] | None = None,
        pending: list[dict[str, Any]] | None = None,
    ) -> None:
        waiting = {request["call_id"]: request for request in pending or []}
        running: dict[str, float] = {}
        counted = {} if counted is None else counted
        async for sse in events:
            if sse.event == "session-ended":
                raise RuntimeError(f"the stream ended the session: {sse.data}")
            if sse.event not in ("record", "delta"):
                continue
            body = sse.json()
            event = body["payload"] if sse.event == "record" else body
            if event.get("turn_id") != turn_id:
                continue
            kind = event.get("type")
            if event.get("model"):
                self.meter.models.add(event["model"])
            if kind == "message.delta":
                turn.token()
                continue
            turn.event()
            turn.pause()
            if kind == "message.done":
                self.said.append(str(event.get("text") or ""))
            elif kind == "tool.started":
                running[event.get("call_id")] = turn.clock()
            elif kind == "tool.finished":
                since = running.pop(event.get("call_id"), None)
                if event.get("duration_ms") is not None:
                    turn.tool(event["tool"], event["duration_ms"] / 1000)
                elif since is not None:
                    turn.tool(event["tool"], turn.clock() - since)
            elif kind == "approval.requested":
                waiting[event["call_id"]] = event
                asked.append(event)
            elif kind == "approval.decided":
                waiting.pop(event["call_id"], None)
            elif kind == "usage":
                self.meter.usage(_new_tokens(event, counted))
            elif kind == "turn.finished":
                status = event.get("status")
                if status in ("waiting_approval", "paused") and waiting:
                    if status == "paused":  # the budget paused it: approving goes on
                        self.meter.extra["continues"] = self.meter.extra.get("continues", 0) + 1
                    turn.wait()
                    decisions = [self.decider(dataset, request) for request in waiting.values()]
                    waiting.clear()
                    await self.decide(session, decisions)
                    turn.resume()
                    continue
                turn.finish()
                if status in ("incomplete", "interrupted"):  # the caller sends "continue"
                    self.unfinished = status
                    return
                if status != "done":
                    raise RuntimeError(f"turn {status}: {event.get('error')}")
                return
        raise RuntimeError("the stream closed before the turn finished")


def request_text(
    files: list[str], file: str, name: str, document: str, topic: tuple[str, str] | None = None
) -> str:
    """What the one turn on ``file`` says."""
    if topic is None:
        text = REQUEST.format(files=", ".join(files), file=file, name=name, document=document)
    else:
        head = TOPIC.format(title=topic[0], design=topic[1])
        text = head + TOPIC_REQUEST.format(file=file, name=name, document=document)
    return text[:REQUEST_LIMIT]


def _finding(file: str, found: dict[str, Any]) -> dict[str, Any]:
    """A Finding of the platform in the words of the mapping."""
    return {
        "kind": found["kind"],
        "file": file,
        "columns": found.get("columns") or [],
        "numbers": {**(found.get("counts") or {}), **(found.get("statistics") or {})},
    }


def _version_questions(asked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = []
    for request in asked:
        arguments = request.get("arguments") or {}
        if request.get("tool") == "ask_researcher" and re.search(
            mapping.VERSION_QUESTION, str(arguments.get("question")), re.IGNORECASE
        ):
            options = sorted(str(o) for o in arguments.get("options") or [])
            found.append(
                {
                    "kind": "version_question",
                    "file": "",
                    "columns": [],
                    "numbers": {"files": options} if options else {},
                }
            )
    return found


async def _optional(platform: Platform, path: str) -> Any:
    """A document that is carried but not scored: a refusal is kept as such."""
    try:
        return await platform.get(path)
    except httpx.HTTPStatusError as error:
        if error.response.status_code >= 500:
            raise
        return {"refused": error.response.status_code}


async def _dataset(
    platform: Platform,
    paths: dict[str, Path],
    dataset: str,
    seconds: float,
    turn: bool,
    topic: tuple[str, str] | None,
) -> dict[str, Any]:
    await platform.sign_in()
    project = (
        await platform.post(
            "/projects", json={"name": f"bench s1 {dataset} {uuid.uuid4().hex[:8]}"}
        )
    )["id"]
    files = {tables.basename(name): path for name, path in paths.items()}
    intakes = {f: await platform.intake(project, f, path) for f, path in files.items()}
    findings: list[dict[str, Any]] = []
    asked: list[dict[str, Any]] = []
    handoff: dict[str, Any] = {}
    for file, version in intakes.items():
        made = await platform.post(
            f"/projects/{project}/workspaces", json={"kind": "data", "name": file}
        )
        workspace = f"/projects/{project}/workspaces/{made['id']}"
        await platform.post(
            f"{workspace}/data/open",
            json={"version_id": version, "purpose": "predict_or_test" if topic else "explore"},
        )
        async with asyncio.timeout(seconds):
            await platform.checks(workspace, version)
        if turn:
            opened = await platform.post(f"{workspace}/sessions", json={"mode": "auto"})
            session = f"{workspace}/sessions/{opened['id']}"
            name, document = tables.document(files[file]) or ("none", "")
            text = request_text(list(files), file, name, document, topic)
            try:
                async with asyncio.timeout(seconds):
                    await platform.turn(workspace, session, dataset, text, asked)
            except TimeoutError:
                # the record keeps what the agent wrote before its time ran out: it is read below
                platform.meter.extra.setdefault("timed_out", []).append(file)
                await platform.cancel(session)
        read = await platform.get(f"{workspace}/data/findings")
        findings += [_finding(file, f) for f in read if f.get("source") != "rejected"]
        handoff[file] = {
            "handoff": await _optional(platform, f"{workspace}/data/handoff"),
            "progress": await _optional(platform, f"{workspace}/data/progress"),
        }
    return {"findings": findings + _version_questions(asked), "handoff": handoff}


def run_dataset(
    paths: dict[str, Path],
    connection: dict[str, str],
    transport: httpx.AsyncBaseTransport | None = None,
    meter: Meter | None = None,
    turn: bool = True,
    topic: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """The report of the platform on one dataset. ``transport`` replaces the network."""
    meter = meter or Meter()
    if not turn:
        meter.stated_usd = 0.0  # no model is called: nothing to price
    files = [tables.basename(name) for name in paths]
    dataset = mapping.dataset_of(files) or "unknown"
    url = connection["url"].rstrip("/")
    parts = urlsplit(url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    timeout = float(os.environ.get("BENCH_TURN_TIMEOUT", "1800"))

    async def go() -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=url,
            cookies={COOKIE: connection["token"]},
            headers={"Origin": origin},
            transport=transport,
            timeout=600,
        ) as client:
            platform = Platform(client, meter)
            found = await _dataset(platform, paths, dataset, timeout, turn, topic)
            if platform.said:
                meter.extra["explanation"] = "\n\n".join(platform.said)
            return found

    try:
        raw = asyncio.run(go())
    except Exception as error:
        meter.errors += 1
        raise AdapterError(f"{type(error).__name__}: {error}", meter.summary()) from error
    meter.extra["reported"] = raw["findings"]
    return {
        "findings": mapping.map_findings(raw["findings"], files),
        "handoff": raw["handoff"],
        "run": meter.summary(),
    }
