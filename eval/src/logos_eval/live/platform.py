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


#: The product's time budget for one turn of the researcher (the Bank journey in auto mode):
#: measured and reported, the turn is never cut at it.
BUDGET_SECONDS = 25 * 60


def _unshown(record: dict[str, Any]) -> dict[str, Any]:
    """A record without the output of a Run the model was allowed to see: that output is the
    ledger of what it saw, kept on purpose; every other field is still searched for rows."""
    payload = record.get("payload") or {}
    data = payload.get("data")
    if not (
        isinstance(data, dict)
        and str(data.get("id", "")).startswith("run-")
        and data.get("output_status") in ("shown", "partial")
    ):
        return record
    kept = {**payload, "data": {k: v for k, v in data.items() if k != "output"}}
    if isinstance(payload.get("core"), str):  # the same Run as the core wrote it, as JSON text
        core = json.loads(payload["core"])
        if isinstance(core.get("object"), dict):
            core["object"] = {k: v for k, v in core["object"].items() if k != "output"}
        kept["core"] = json.dumps(core, ensure_ascii=False)
    return {**record, "payload": kept}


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
        #: a project used again (``LIVE_DSW``) holds what earlier runs spent: the ledger's totals
        #: and the turns already booked when this run began
        self.spent_before = {"input": 0, "output": 0}
        self.turns_before: set[str] = set()
        self._workspace = ""
        self._mode = "auto"
        self._requests: dict[str, dict[str, Any]] = {}
        self._turn_usage: dict[str, dict[str, int]] = {}

    # ---- the stream -----------------------------------------------------------------------------

    async def _follow(
        self, events, turn, session, dataset, turn_id, asked, *, pending=None
    ) -> None:
        self.followed.add(turn_id)
        await super()._follow(
            self._watched(events), turn, session, dataset, turn_id, asked,
            counted=self._turn_usage.setdefault(turn_id, {}), pending=pending,
        )  # fmt: skip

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
            # the phases are the platform's, the same route for every kind of Workspace
            read = await self.get(f"{self._workspace}/phases")
        except httpx.HTTPStatusError:
            return []  # nothing read yet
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
            raw = (await self.versions(dataset, "original"))[0]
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
            raise Refusal(0, f"the {what} job failed: {job.get('error') or job['status']}")
        await self.progress()
        return job.get("result")

    async def session(self, workspace: str, mode: str = "auto") -> str:
        made = await self.call("POST", f"{workspace}/sessions", json={"mode": mode})
        self._mode = mode
        return f"{workspace}/sessions/{made['id']}"

    async def resume(self, workspace: str, session: str, dataset: str) -> bool:
        """Resume the existing turn from its journal after losing the client connection."""
        state = await self.call("GET", session)
        if state["status"] not in ("running", "waiting_approval") or not state["turn_id"]:
            return False
        turn_id = state["turn_id"]
        rows = await self.records(workspace)
        state = await self.call("GET", session)
        if state["turn_id"] != turn_id or state["status"] == "idle":
            return False
        pending: dict[str, dict[str, Any]] = {}
        wait_recorded = False
        for row in rows:
            payload = row.get("payload") or {}
            if payload.get("turn_id") != turn_id:
                continue
            if row["kind"] == "approval.requested":
                pending[payload["call_id"]] = payload
                wait_recorded = False
            elif row["kind"] == "approval.decided":
                pending.pop(payload["call_id"], None)
            elif row["kind"] == "turn.finished":
                wait_recorded = payload.get("status") in ("waiting_approval", "paused")
        self._requests.update(pending)
        self._workspace = workspace
        async with aconnect_sse(
            self.client,
            "GET",
            f"{api.PREFIX}{workspace}/events",
            headers={"Last-Event-ID": str(rows[-1]["seq"] if rows else 0)},
            timeout=httpx.Timeout(60, read=None),
        ) as stream:
            if state["status"] == "waiting_approval" and pending and wait_recorded:
                await self.decide(
                    session, [self.decider(dataset, item) for item in pending.values()]
                )
                pending.clear()
            await self._follow(
                self._resumed(stream, workspace),
                self.meter.turn(),
                session,
                dataset,
                turn_id,
                [],
                pending=list(pending.values()),
            )
        return True

    async def say(self, workspace: str, session: str, dataset: str, text: str) -> bool:
        """One turn to its end, and what every turn must have: tokens, money and latency."""
        self._workspace = workspace
        number = len(self.meter.turns) + 1
        before = self.meter.tokens["input"] + self.meter.tokens["output"]
        worked = self.meter.worked()
        self.monitor.line(f"lượt {number} bắt đầu")
        try:
            async with asyncio.timeout(self.turn_seconds):
                self.unfinished = None
                await self.turn(workspace, session, dataset, text[: api.REQUEST_LIMIT])
                await self._continue(workspace, session, dataset)
        except (TimeoutError, httpx.ReadError, httpx.RemoteProtocolError):
            try:
                async with asyncio.timeout(self.turn_seconds):
                    if not await self.resume(workspace, session, dataset):
                        raise RuntimeError("The session has no turn to resume")
                    await self._continue(workspace, session, dataset)
            except Exception as error:  # the message may quote data
                return self.monitor.check(f"lượt {number} chạy xong", False, type(error).__name__)
        except Exception as error:  # the message may quote data: only its type is shown
            return self.monitor.check(f"lượt {number} chạy xong", False, type(error).__name__)
        done = self.meter.turns[-1].done
        used = self.meter.tokens["input"] + self.meter.tokens["output"] - before
        # the product's budget is measured, never enforced by cutting the turn: on the work the
        # platform measured, its "continue" turns included, the researcher's waits apart
        took = self.meter.worked() - worked
        self.monitor.check(
            f"lượt {number} trong ngân sách {BUDGET_SECONDS // 60} phút",
            took <= BUDGET_SECONDS,
            f"{took:.0f}s",
        )
        self.monitor.line(f"lượt {number} kết thúc", done)
        return self.monitor.check(
            f"lượt {number} có token, tiền và độ trễ",
            used > 0 and self.meter.usd() is not None and done is not None,
            f"{used} token, {self.meter.usd()} USD, {done and round(done, 1)}s",
        )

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

    async def use_again(self, workspace: str) -> None:
        """Set what the project spent before this run apart: only this run's is checked."""
        usage = await self.call("GET", f"/projects/{self.project}/spending/usage")
        budget = usage.get("budget") or {}
        self.monitor.line(
            f"dự án dùng lại: còn {budget.get('remaining')} token trong tháng "
            f"({budget.get('status')})"
        )
        if budget.get("enforced") and budget.get("status") == "exceeded":
            # every turn would be refused: stop before spending on a run that cannot go on
            raise RuntimeError(
                "the reused project spent its monthly token limit: a Project Manager raises it "
                "in Settings → Spending before this run"
            )
        self.spent_before = {k: usage["totals"].get(f"{k}_tokens") or 0 for k in self.spent_before}
        self.turns_before = {
            (r.get("payload") or {}).get("turn_id")
            for r in await self.records(workspace)
            if r.get("kind") == "usage"
        }

    async def closing_checks(self, planted: Sequence[str] = ()) -> None:
        written = []
        # every usage the record holds, of every turn: a turn cut short by the time limit goes on
        # on the platform, and its later usage is in the record, not in what the meter followed
        recorded = {"input": 0, "output": 0}
        outside = {"input": 0, "output": 0}  # usage of runs no turn of ours followed (critic)
        for workspace in self.workspaces:
            await self.critique_settled(workspace)
            records = await self.records(workspace)
            counted: dict[str, dict[str, int]] = {}
            for body in records:
                self.monitor.record(body)  # Run, Look and Finding made outside a turn
                used = body.get("payload") or {}
                if body.get("kind") == "usage" and used.get("turn_id") not in self.turns_before:
                    new = api._new_tokens(used, counted.setdefault(used.get("turn_id"), {}))
                    for kind in recorded:
                        recorded[kind] += new.get(f"{kind}_tokens") or 0
                        if used.get("turn_id") not in self.followed:
                            outside[kind] += new.get(f"{kind}_tokens") or 0
            written.append(json.dumps([_unshown(r) for r in records], ensure_ascii=False))
        canaries = self.canaries | set(planted)
        for name, read in (("sự kiện và Study Record", None), ("log của management", self.logs)):
            try:
                streamed = [_unshown({"payload": e})["payload"] for e in self.events]
                text = "\n".join(written + [json.dumps(streamed, ensure_ascii=False)])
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
        ledger = [
            (usage["totals"].get(f"{k}_tokens") or 0) - self.spent_before[k]
            for k in ("input", "output")
        ]
        # what the meter followed plus the rest, or the record's whole count when it holds more
        events = [max(self.meter.tokens[k] + outside[k], recorded[k]) for k in ("input", "output")]
        self.monitor.check(
            "sổ chi phí khớp sự kiện usage",
            ledger == events,
            f"sổ {ledger}, sự kiện {events} (vào, ra)",
        )
