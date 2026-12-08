"""The S1 client of the platform, watched: each event goes to the monitor before the client reads
it, and a scenario may change how the simulated researcher decides. Plus the calls the scenarios
need beside it, and the three checks every scenario makes."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx
from httpx_sse import ServerSentEvent, aconnect_sse

from logos_eval.live.monitor import Monitor
from logos_eval.s1 import api
from logos_eval.s1.meter import Meter

CONTINUE = "tiếp tục"
PREDICTION = "Tôi đoán cột liên quan mạnh nhất sẽ vượt mức nhiễu."
#: how many rows of an uploaded table are searched for in what left the platform
ROW_SAMPLE = 400

Answer = Callable[[dict[str, Any], dict[str, Any]], None]


class Refusal(Exception):
    """A call the platform refused."""

    def __init__(self, status: int, text: str) -> None:
        super().__init__(f"{status} {text[:300]}")
        self.status, self.text = status, text


class Live(api.Platform):
    def __init__(
        self,
        client: httpx.AsyncClient,
        meter: Meter,
        monitor: Monitor,
        *,
        logs: Callable[[], str],
        tamper: Callable[[str, str], None],
        turn_seconds: float = 1800,
    ) -> None:
        super().__init__(client, meter)
        self.monitor, self.logs, self.tamper = monitor, logs, tamper
        self.turn_seconds = turn_seconds
        self.max_continues = 3  # how many times a scenario sends "continue" to one turn
        self.unfinished: str | None = None
        self.project = ""
        self.workspaces: dict[str, str] = {}  # path -> id
        self.canaries: set[str] = set()
        self.events: list[dict[str, Any]] = []  # payloads of the turns, in order
        self.followed: set[str] = set()  # the turns whose usage the meter counted
        self.answer: Answer | None = None
        self._workspace = ""
        self._mode = "auto"
        self._requests: dict[str, dict[str, Any]] = {}

    # ---- the stream -----------------------------------------------------------------------------

    async def _follow(self, events, turn, session, dataset, turn_id, asked) -> None:
        self.followed.add(turn_id)
        await super()._follow(self._watched(events), turn, session, dataset, turn_id, asked)

    async def _watched(
        self, events: AsyncIterator[ServerSentEvent]
    ) -> AsyncIterator[ServerSentEvent]:
        async for sse in events:
            if sse.event in ("record", "delta"):
                body = sse.json()
                payload = body.get("payload") or body
                if payload.get("type") != "message.delta" and self.monitor.record(body):
                    self.events.append(payload)
                    if payload.get("type") == "approval.requested":
                        self._requests[payload["call_id"]] = payload
                    if payload.get("type") in ("tool.finished", "turn.finished"):
                        await self.progress()
            yield sse

    async def decide(self, session: str, decisions: list[dict[str, Any]]) -> None:
        for decision in decisions:
            request = self._requests.get(decision["call_id"], {})
            if self.answer is not None:
                self.answer(request, decision)
            guided = self._mode == "guided" and decision.get("approve")
            answered = decision.get("answer") is not None or decision.get("response") is not None
            if guided and not answered:
                decision.setdefault("prediction", PREDICTION)
            self.monitor.decision(request, decision)
        await super().decide(session, decisions)

    async def progress(self) -> list[dict[str, Any]]:
        try:
            read = await self.get(f"{self._workspace}/data/progress")
        except httpx.HTTPStatusError:
            return []  # nothing checked yet
        phases = read.get("phases") or []
        self.monitor.phases(phases)
        return phases

    # ---- calls ----------------------------------------------------------------------------------

    async def call(self, method: str, path: str, **body: Any) -> Any:
        response = await self.client.request(method, f"{api.PREFIX}{path}", **body)
        if response.is_error:
            raise Refusal(response.status_code, response.text)
        return response.json()["data"]

    async def refused(self, method: str, path: str, **body: Any) -> str:
        """The body of the refusal of a call that must be refused; "" when it went through."""
        try:
            await self.call(method, path, **body)
        except Refusal as error:
            return error.text
        return ""

    async def new_project(self) -> str:
        await self.sign_in()
        name = f"live data {self.monitor.scenario} {uuid.uuid4().hex[:8]}"
        self.project = (await self.call("POST", "/projects", json={"name": name}))["id"]
        return self.project

    async def settings(self, section: str, **values: Any) -> None:
        path = f"/projects/{self.project}/settings"
        version = (await self.call("GET", path))["version"]
        await self.call("PATCH", f"{path}/{section}", json={"version": version, "values": values})

    def guard_rows(self, data: bytes) -> None:
        """Remember rows of an uploaded table: none of them may show up in events or logs."""
        rows = [r for r in data.decode("utf-8", errors="replace").splitlines()[1:] if len(r) >= 20]
        self.canaries.update(rows[:: max(1, len(rows) // ROW_SAMPLE)])

    async def versions(self, dataset: str, kind: str) -> list[dict[str, Any]]:
        path = f"/projects/{self.project}/datasets/{dataset}/versions"
        return await self.call("GET", path, params={"kind": kind})

    async def upload(
        self, name: str, filename: str, data: bytes, *, dataset: str | None = None
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """A new dataset, or a new raw version of one: (dataset id, raw version, its intake)."""
        files = {"file": (filename, data, "application/octet-stream")}
        base = f"/projects/{self.project}/datasets"
        if dataset is None:
            made = await self.call("POST", base, data={"name": name}, files=files)
            dataset = made["id"]
            raw = (await self.versions(dataset, "raw"))[0]
        else:
            raw = await self.call("POST", f"{base}/{dataset}/versions", files=files)
        if filename.endswith((".csv", ".tsv")):
            self.guard_rows(data)
        intakes = await self.versions(dataset, "intake")
        intake = next((v for v in intakes if v["parent_version_id"] == raw["id"]), None)
        if intake is None:
            raise Refusal(0, f"{filename}: the platform made no intake")
        return dataset, raw, intake

    async def workspace(self, name: str) -> str:
        made = await self.call(
            "POST", f"/projects/{self.project}/workspaces", json={"kind": "data", "name": name}
        )
        path = f"/projects/{self.project}/workspaces/{made['id']}"
        self.workspaces[path] = made["id"]
        self._workspace = path
        return path

    async def open(
        self, workspace: str, version: str, purpose: str = "explore", outcome: str | None = None
    ) -> dict[str, Any]:
        body = {"version_id": version, "purpose": purpose, "outcome": outcome}
        return await self.call("POST", f"{workspace}/data/open", json=body)

    async def job(self, workspace: str, what: str, **body: Any) -> Any:
        """A job of the data Workspace (checks, seal, verify), waited for."""
        started = self.monitor.clock()
        async with asyncio.timeout(self.turn_seconds):
            job = await self.call("POST", f"{workspace}/data/{what}", json=body)
            while job["status"] == "queued":
                await asyncio.sleep(1)
                job = await self.call("GET", f"{workspace}/data/jobs/{job['id']}")
        self.monitor.line(f"việc {what}: {job['status']}", self.monitor.clock() - started)
        if job["status"] != "finished":
            raise Refusal(0, f"the {what} job failed")
        await self.progress()
        return job.get("result")

    async def session(self, workspace: str, mode: str = "auto") -> str:
        made = await self.call("POST", f"{workspace}/sessions", json={"mode": mode})
        self._mode = mode
        return f"{workspace}/sessions/{made['id']}"

    async def say(self, workspace: str, session: str, dataset: str, text: str) -> bool:
        """One turn to its end, and what every turn must have: tokens, money and latency."""
        self._workspace = workspace
        number = len(self.meter.turns) + 1
        before = self.meter.tokens["input"] + self.meter.tokens["output"]
        self.monitor.line(f"lượt {number} bắt đầu")
        try:
            async with asyncio.timeout(self.turn_seconds):
                self.unfinished = None
                await self.turn(workspace, session, dataset, text[: api.REQUEST_LIMIT])
                await self._continue(workspace, session, dataset)
        except Exception as error:  # the message may quote data: only its type is shown
            return self.monitor.check(f"lượt {number} chạy xong", False, type(error).__name__)
        await self.decide_items(workspace)
        done = self.meter.turns[-1].done
        used = self.meter.tokens["input"] + self.meter.tokens["output"] - before
        self.monitor.line(f"lượt {number} kết thúc", done)
        return self.monitor.check(
            f"lượt {number} có token, tiền và độ trễ",
            used > 0 and self.meter.usd() is not None and done is not None,
            f"{used} token, {self.meter.usd()} USD, {done and round(done, 1)}s",
        )

    async def decide_items(self, workspace: str) -> list[dict[str, Any]]:
        """Decide what waits in the researcher's list of decisions (``progress.decisions``), as a
        researcher who looks at the list does: the seal proposed is clicked; of the others, in
        turn, one is confirmed as the agent applied it (the recommended choice), one gets an
        answer of their own ("Khác") and one is left for later. Nothing is forced: what is left
        stays provisional and becomes a limitation in the handoff. The publication keeps its own
        route. Each decision is one line of the monitor."""
        try:
            read = await self.get(f"{workspace}/data/progress")
        except httpx.HTTPStatusError:
            return []
        made = []
        for n, item in enumerate(read.get("decisions") or []):
            if item["kind"] in ("publish", "phase") or item["state"] == "deferred":
                continue
            body = self._choice(item, n)
            if body is None:
                continue
            try:
                await self.call("POST", f"{workspace}/data/decisions/{item['id']}", json=body)
            except Refusal as error:
                self.monitor.line(f"quyết định {item['id']} bị từ chối: {error.status}")
                continue
            self.monitor.line(f"quyết định {item['id']}: {body['response']}")
            made.append({"item": item["id"], **body})
        return made

    def _choice(self, item: dict[str, Any], n: int) -> dict[str, Any] | None:
        if item["kind"] == "seal":
            proposed = item.get("value") if isinstance(item.get("value"), dict) else None
            return (
                {"response": "decide", "value": proposed} if proposed else {"response": "delegate"}
            )
        turn = n % 3
        if turn == 2:
            return {"response": "defer"}
        if item["kind"] == "prediction":
            return {"response": "decide", "value": PREDICTION}
        if item["state"] != "provisional":
            return None  # nothing applied to confirm, and no words of their own for it
        if turn == 1 and item["kind"] == "timing":  # their own answer: known before
            return {"response": "decide", "value": "known_before", "reason": "Tôi biết trước."}
        return {"response": "decide", "value": item.get("value"), "reason": "Đồng ý gợi ý."}

    async def _continue(self, workspace: str, session: str, dataset: str) -> None:
        """A turn that ended ``incomplete`` or ``interrupted`` is sent "continue", as many times
        as the scenario allows; what these cost is kept apart for the table."""
        sent = 0
        while self.unfinished is not None:
            if sent >= self.max_continues:
                raise RuntimeError(f"turn {self.unfinished} after {sent} times of continue")
            before = self.meter.tokens["input"] + self.meter.tokens["output"]
            usd = self.meter.usd() or 0.0
            began = self.monitor.clock()
            self.unfinished = None
            sent += 1
            self.monitor.line(f'người giả lập gửi "{CONTINUE}" (lần {sent})')
            await self.turn(workspace, session, dataset, CONTINUE)
            extra = self.meter.extra
            extra["continues"] = extra.get("continues", 0) + 1
            extra["continue_tokens"] = extra.get("continue_tokens", 0) + (
                self.meter.tokens["input"] + self.meter.tokens["output"] - before
            )
            extra["continue_usd"] = extra.get("continue_usd", 0.0) + (
                (self.meter.usd() or 0.0) - usd
            )
            extra["continue_seconds"] = extra.get("continue_seconds", 0.0) + (
                self.monitor.clock() - began
            )

    async def records(self, workspace: str) -> list[dict[str, Any]]:
        """The Study Record of one Workspace, read from its stream up to its last entry."""
        listed = await self.call("GET", f"/projects/{self.project}/workspaces")
        last = next(w["last_seq"] for w in listed if w["id"] == self.workspaces[workspace])
        found: list[dict[str, Any]] = []
        if not last:
            return found
        async with (
            asyncio.timeout(120),
            aconnect_sse(
                self.client,
                "GET",
                f"{api.PREFIX}{workspace}/events",
                timeout=httpx.Timeout(60, read=None),
            ) as stream,
        ):
            async for sse in stream.aiter_sse():
                if sse.event != "record":
                    continue
                found.append(sse.json())
                if found[-1]["seq"] >= last:
                    break
        return found

    async def critique_settled(self, workspace: str) -> None:
        """Wait for a critique still running: it writes records and spends after its job ends."""
        async with asyncio.timeout(self.turn_seconds):
            while True:
                try:
                    read = await self.call("GET", f"{workspace}/data/critique")
                except Refusal:
                    return
                if (read or {}).get("state") != "running":
                    return
                await asyncio.sleep(1)

    # ---- the checks of every scenario -----------------------------------------------------------

    async def closing_checks(self, planted: Sequence[str] = ()) -> None:
        written = []
        outside = {"input": 0, "output": 0}  # usage of runs no turn of ours followed (critic)
        for workspace in self.workspaces:
            await self.critique_settled(workspace)
            records = await self.records(workspace)
            counted: dict[str, dict[str, int]] = {}
            for body in records:
                self.monitor.record(body)  # Run, Look and Finding made outside a turn
                used = body.get("payload") or {}
                if body.get("kind") == "usage" and used.get("turn_id") not in self.followed:
                    new = api._new_tokens(used, counted.setdefault(used.get("turn_id"), {}))
                    for kind in outside:
                        outside[kind] += new.get(f"{kind}_tokens") or 0
            written.append(json.dumps(records, ensure_ascii=False))
        canaries = self.canaries | set(planted)
        for name, read in (("sự kiện và Study Record", None), ("log của management", self.logs)):
            try:
                text = "\n".join(written + [json.dumps(self.events, ensure_ascii=False)])
                text = text if read is None else read()
            except Exception as error:
                self.monitor.check(f"không giá trị dòng thô trong {name}", False, repr(error)[:80])
                continue
            leaked = sum(1 for c in canaries if c in text)
            self.monitor.check(
                f"không giá trị dòng thô trong {name}",
                leaked == 0,
                f"{leaked}/{len(canaries)} giá trị dò thấy",
            )
        usage = await self.call("GET", f"/projects/{self.project}/spending/usage")
        ledger = [usage["totals"].get(f"{k}_tokens") or 0 for k in ("input", "output")]
        events = [self.meter.tokens[k] + outside[k] for k in ("input", "output")]
        self.monitor.check(
            "sổ chi phí khớp sự kiện usage",
            ledger == events,
            f"sổ {ledger}, sự kiện {events} (vào, ra)",
        )
