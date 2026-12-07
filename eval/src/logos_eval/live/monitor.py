"""One line per milestone of a scenario, printed and appended to ``summary.log`` as it happens.

A line holds names, counts and states only: never a question's words, an answer, an argument, an
output or a cell of data."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from logos_eval.s1.meter import Meter
from logos_eval.s1.person import DONT_KNOW

CRITIQUE = "critique"
#: records outside the events of a turn that are a milestone of their own
NOTES = ("ask.", "claim.lowered", "input.", "seal.decided", "rule.")


def _name(value: Any) -> str:
    """A kind or a tool name; anything that is not shaped like one is not repeated."""
    text = str(value or "")
    return text if re.fullmatch(r"[A-Za-z0-9_.]{1,60}", text) else "khác"


class Monitor:
    def __init__(
        self,
        folder: Path,
        scenario: int,
        meter: Meter,
        out: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "summary.log"
        self.scenario, self.meter, self.clock = scenario, meter, clock
        self.out = out or (lambda text: print(text, flush=True))
        self.step = "-"
        self.checks: list[tuple[str, str, bool]] = []
        self.runs: set[str] = set()
        self.looks: set[str] = set()
        self.started = self.last = clock()
        self._seen: set[tuple[str, Any]] = set()
        self._phases: dict[str, str] = {}
        self._tools: dict[str, float] = {}
        self._findings: set[str] = set()

    def line(self, event: str, seconds: float | None = None) -> None:
        now = self.clock()
        seconds, self.last = now - self.last if seconds is None else seconds, now
        tokens = self.meter.tokens["input"] + self.meter.tokens["output"]
        usd = self.meter.usd()
        text = " | ".join(
            [
                datetime.now().strftime("%H:%M:%S"),
                f"kb{self.scenario}",
                self.step,
                event,
                f"{tokens} token, " + ("? USD" if usd is None else f"{usd:.4f} USD"),
                f"{seconds:.1f}s",
            ]
        )
        self.out(text)
        with self.path.open("a", encoding="utf-8") as sink:
            sink.write(text + "\n")

    def check(self, name: str, passed: bool, seen: Any) -> bool:
        self.checks.append((name, str(seen), bool(passed)))
        self.line(f"{'ĐẠT' if passed else 'TRƯỢT'}: {name} (thấy: {seen})")
        return bool(passed)

    # ---- the stream -----------------------------------------------------------------------------

    def record(self, body: dict[str, Any]) -> bool:
        """One record (or live delta) of a Workspace's stream; False when it was already seen
        (each turn's stream replays the Workspace from its start)."""
        if body.get("seq") is not None:
            key = (str(body.get("workspace_id")), body["seq"])
            if key in self._seen:
                return False
            self._seen.add(key)
        payload = body.get("payload") or body
        kind = body.get("kind") or payload.get("type") or ""
        if body.get("object_kind"):
            self._object(body, payload.get("data") or {})
        elif kind in ("tool.started", "tool.finished"):
            self._tool(kind, payload)
        elif kind == "approval.requested":
            arguments = payload.get("arguments") or {}
            if payload.get("tool") == "ask_researcher":
                options = len(arguments.get("options") or [])
                self.line(
                    f"câu hỏi cho người dùng (loại {_name(arguments.get('kind'))}, "
                    f"{options} phương án)"
                )
            else:
                self.line(f"lời gọi chờ duyệt: {_name(payload.get('tool'))}")
        elif kind == "turn.finished" and payload.get("status") == "failed":
            self.line(f"lỗi: lượt hỏng ({_name(payload.get('error'))})")
        elif kind.startswith(NOTES):
            self.line(f"ghi: {_name(kind)}")
        return True

    def _tool(self, kind: str, payload: dict[str, Any]) -> None:
        name, call = _name(payload.get("tool")), str(payload.get("call_id"))
        what = f"phản biện (model {payload.get('model')})" if name == CRITIQUE else f"tool {name}"
        if kind == "tool.started":
            self._tools[call] = self.clock()
            self.line(f"{what} bắt đầu")
            return
        since = self._tools.pop(call, None)
        milliseconds = payload.get("duration_ms")
        if milliseconds is not None:
            seconds = milliseconds / 1000
        else:
            seconds = None if since is None else self.clock() - since
        self.line(f"{what} kết thúc: {_name(payload.get('status'))}", seconds)

    def _object(self, body: dict[str, Any], data: dict[str, Any]) -> None:
        kind, key = body["object_kind"], str(body.get("object_id"))
        if kind == "data.run" and key not in self.runs:
            self.runs.add(key)
            self.line("Run: ok" if data.get("status") == "ok" else "Run: lỗi")
        elif kind == "data.look" and key not in self.looks:
            self.looks.add(key)
            self.line("Look")
        elif kind == "data.finding" and key not in self._findings:
            if data.get("kind") in ("clear", "skipped"):
                return
            self._findings.add(key)
            columns = ", ".join(str(c) for c in (data.get("columns") or [])[:5])
            self.line(f"Finding mới: {_name(data.get('kind'))} [{columns}]")

    def decision(self, request: dict[str, Any], decision: dict[str, Any]) -> None:
        answer = decision.get("answer")
        if answer is None:
            word = "duyệt" if decision.get("approve") else "từ chối"
            self.line(f"quyết định: {word} {_name(request.get('tool'))}")
            return
        options = [str(o) for o in (request.get("arguments") or {}).get("options") or []]
        if answer == DONT_KNOW:
            said = DONT_KNOW
        elif answer in options:
            said = f"chọn phương án {options.index(answer) + 1}/{len(options)}"
        else:
            said = "trả lời theo tài liệu"
        self.line(f"người giả lập trả lời: {said}")

    def phases(self, phases: list[dict[str, Any]]) -> None:
        """The nine steps: a line when one starts and when it is done."""
        words = {"in_progress": "bắt đầu", "done": "xong", "not_started": "mở lại"}
        for phase in phases:
            key, state = phase["key"], phase["state"]
            before = self._phases.get(key, "not_started")
            self._phases[key] = state
            if state != before:
                self.step = f"bước {phase['phase']}"
                self.line(f"{phase.get('name', key)}: {words.get(state, state)}")

    # ---- the end --------------------------------------------------------------------------------

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(ok for _, _, ok in self.checks)

    def table(self) -> str:
        tokens = self.meter.tokens["input"] + self.meter.tokens["output"]
        usd = self.meter.usd()
        rows = [
            f"\n## Kịch bản {self.scenario}",
            "| phải thấy | thấy | đạt |",
            "| --- | --- | --- |",
            *(f"| {n} | {s} | {'đạt' if ok else 'TRƯỢT'} |" for n, s, ok in self.checks),
            f"\nTiền: {'?' if usd is None else f'{usd:.4f}'} USD · token: {tokens} · "
            f"thời gian: {self.clock() - self.started:.0f}s · Run: {len(self.runs)} · "
            f"Look: {len(self.looks)}",
        ]
        text = "\n".join(rows)
        self.out(text)
        with self.path.open("a", encoding="utf-8") as sink:
            sink.write(text + "\n")
        return text
