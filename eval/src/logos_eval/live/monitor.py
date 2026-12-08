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
from logos_eval.s1.person import labels

CRITIQUE = "critique"
#: records outside the events of a turn that are a milestone of their own
NOTES = ("ask.", "claim.lowered", "input.", "seal.decided", "rule.", "critic.answer_")
#: how a response to a question shows on a line (never its words)
RESPONSES = {"clarify": "hỏi lại", "delegate": "giao cho hệ thống", "defer": "để sau"}


def cause(text: Any) -> str:
    """The cause of a refusal: its words up to the first ';', without the 'refused:' head, on one
    line. Two refusals of one cause name the same thing the same way."""
    words = " ".join(str(text or "").split()).removeprefix("refused:").strip()
    return words.split(";", 1)[0].strip()[:120] or "khác"


def _name(value: Any) -> str:
    """A kind or a tool name; anything that is not shaped like one is not repeated."""
    text = str(value or "")
    return text if re.fullmatch(r"[A-Za-z0-9_.]{1,60}", text) else "khác"


def _text(value: Any) -> str:
    """The title or the reason of a call: one line of words the agent wrote about itself."""
    return " ".join(str(value or "").split())[:160]


def _ended(what: str, payload: dict[str, Any]) -> str:
    executed, shown = payload.get("execution_status"), payload.get("output_status")
    if executed != "succeeded":
        return f"{what} lỗi khi chạy"
    if shown == "withheld":
        return f"{what} chạy xong, bị giữ lại"
    if shown == "partial":
        return f"{what} chạy xong, giữ lại một phần"
    return f"{what} kết thúc: ran"


def _run_line(data: dict[str, Any]) -> str:
    """A Run by its two statuses: how the code ran, then what of its output may be shown."""
    executed, shown = data.get("execution_status"), data.get("output_status")
    if executed != "succeeded":
        return "Run: lỗi khi chạy"
    if shown == "withheld":
        return "Run: chạy xong, bị giữ lại"
    if shown == "partial":
        fields = _held_fields(data.get("output"))
        return f"Run: chạy xong, giữ lại một phần ({fields} trường)"
    return "Run: ok"


def _held_fields(node: Any) -> int:
    if isinstance(node, dict):
        if set(node) == {"withheld"}:
            return 1
        return sum(_held_fields(v) for v in node.values())
    if isinstance(node, list):
        return sum(_held_fields(v) for v in node)
    return 0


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
        self.tool_seconds: dict[str, list[float]] = {}
        self._said: dict[str, str] = {}  # call id -> "title (why)" of a call that started
        self.runs_held = 0  # Run that ran and had its output held back, in whole or in part
        self.retries = 0  # runs made right after a held-back one
        self.retry_tokens = 0
        self.retry_usd = 0.0
        self.retry_ms = 0.0
        self._after_held = False
        self._findings: set[str] = set()
        self.model_calls = 0
        self.refusals: dict[str, int] = {}  # cause -> count
        self.interruptions: dict[str, int] = {}  # kind of card -> count
        self.per_phase: dict[str, list[float]] = {}  # phase -> [seconds, usd]
        self._phase: tuple[str, float, float] | None = None  # current, since, usd then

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
        elif kind == "agent.reasoning":
            self.line(f"agent suy nghĩ ({int(payload.get('tokens') or 0)} token)")
        elif kind == "usage":
            self._usage(payload)
        elif kind == "approval.requested":
            arguments = payload.get("arguments") or {}
            tool = payload.get("tool")
            card = "câu hỏi" if tool == "ask_researcher" else _name(tool)
            self.interruptions[card] = self.interruptions.get(card, 0) + 1
            if payload.get("tool") == "ask_researcher":
                options = len(arguments.get("options") or [])
                self.line(
                    f"câu hỏi cho người dùng (loại {_name(arguments.get('kind'))}, "
                    f"{options} phương án)"
                )
            else:
                self.line(f"lời gọi chờ duyệt: {_name(payload.get('tool'))}")
        elif kind == "turn.finished" and payload.get("reason") == "provider_unavailable":
            provider = payload.get("provider") or {}
            code = _name(provider.get("status_code")) if provider.get("status_code") else "-"
            attempts = int(provider.get("attempts") or 0)
            seconds = int(provider.get("elapsed_ms") or 0) // 1000
            self.line(
                f"lượt dừng: provider_unavailable (mã {code}, {attempts} lần thử, {seconds}s)"
            )
        elif kind == "turn.finished" and payload.get("status") == "failed":
            self.line(f"lỗi: lượt hỏng ({_name(payload.get('error'))})")
        elif kind == "phase.ready":  # code offers the move to the next phase: a card
            self.interruptions["phase.ready"] = self.interruptions.get("phase.ready", 0) + 1
            self.line("thẻ chuyển pha")
        elif kind.startswith(NOTES):
            self.line(f"ghi: {_name(kind)}")
        return True

    def _tool(self, kind: str, payload: dict[str, Any]) -> None:
        name, call = _name(payload.get("tool")), str(payload.get("call_id"))
        what = f"phản biện (model {payload.get('model')})" if name == CRITIQUE else f"tool {name}"
        if kind == "tool.finished" and payload.get("status") == "refused":
            found = cause(payload.get("refusal"))
            self.refusals[found] = self.refusals.get(found, 0) + 1
        if kind == "tool.started":
            self._tools[call] = self.clock()
            title, why = _text(payload.get("title")), _text(payload.get("why"))
            if title:  # the call said what it does and why, in place of the tool's name
                what = f"{title} ({why})" if why else title
            self._said[call] = what
            self.line(f"{what} bắt đầu")
            return
        what = self._said.pop(call, what)
        seconds = self._seconds(call, payload)
        if seconds is not None:
            self.tool_seconds.setdefault(name, []).append(seconds)
        if payload.get("execution_status") is not None:
            self.line(_ended(what, payload), seconds)
            return
        if payload.get("status") == "withheld":
            self.line(f"{what} chạy xong, kết quả bị giữ lại", seconds)
            return
        self.line(f"{what} kết thúc: {_name(payload.get('status'))}", seconds)

    def _seconds(self, call: str, payload: dict[str, Any]) -> float | None:
        since = self._tools.pop(call, None)
        milliseconds = payload.get("duration_ms")
        if milliseconds is not None:
            return milliseconds / 1000
        return None if since is None else self.clock() - since

    def _usage(self, payload: dict[str, Any]) -> None:
        """The model calls of the turn, and what its held-back runs and the retries after them
        cost."""
        self.model_calls += int(payload.get("calls_started") or 0)
        retries = payload.get("retries") or {}
        self.runs_held += int(retries.get("withheld_runs") or 0)
        self.retries += int(retries.get("retries") or 0)
        self.retry_tokens += int(retries.get("input_tokens") or 0) + int(
            retries.get("output_tokens") or 0
        )
        self.retry_usd += float(retries.get("cost_usd") or 0.0)
        self.retry_ms += float(retries.get("duration_ms") or 0.0)
        if retries.get("withheld_runs"):
            held, again = retries["withheld_runs"], retries.get("retries", 0)
            self.line(f"{held} Run bị giữ lại, {again} lần chạy lại")

    def _object(self, body: dict[str, Any], data: dict[str, Any]) -> None:
        kind, key = body["object_kind"], str(body.get("object_id"))
        if kind == "data.run" and key not in self.runs:
            self.runs.add(key)
            self.line(_run_line(data))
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
        answer, response = decision.get("answer"), decision.get("response")
        if answer is None and response is None:
            word = "duyệt" if decision.get("approve") else "từ chối"
            self.line(f"quyết định: {word} {_name(request.get('tool'))}")
            return
        options = labels(request.get("arguments") or {})
        if response in RESPONSES:
            said = RESPONSES[response]
        elif answer in options:
            said = f"chọn phương án {options.index(answer) + 1}/{len(options)}"
        else:
            said = "trả lời theo tài liệu"
        self.line(f"người giả lập trả lời: {said}")

    def phases(self, phases: list[dict[str, Any]]) -> None:
        """The nine steps: a line when one starts and when it is done."""
        words = {"in_progress": "bắt đầu", "done": "xong", "not_started": "mở lại"}
        now = next((p.get("name", p["key"]) for p in phases if p.get("current")), None)
        if now is not None and (self._phase is None or self._phase[0] != now):
            self._close_phase()
            self._phase = (now, self.clock(), self.meter.usd() or 0.0)
        for phase in phases:
            key, state = phase["key"], phase["state"]
            before = self._phases.get(key, "not_started")
            self._phases[key] = state
            if state != before:
                self.step = f"bước {phase['phase']}"
                self.line(f"{phase.get('name', key)}: {words.get(state, state)}")

    # ---- the end --------------------------------------------------------------------------------

    def _close_phase(self) -> None:
        """Add the time and money since the current phase began to its total."""
        if self._phase is None:
            return
        name, since, usd = self._phase
        spent = self.per_phase.setdefault(name, [0.0, 0.0])
        spent[0] += self.clock() - since
        spent[1] += (self.meter.usd() or 0.0) - usd
        self._phase = (name, self.clock(), self.meter.usd() or 0.0)

    def counts(self) -> list[str]:
        """The model calls, the refusals by cause, the interruptions of the researcher by kind and
        the minutes and money of each phase, as lines of the final table."""
        self._close_phase()
        rows = [f"\nLời gọi model: {self.model_calls}"]
        rows += ["| lời từ chối | số lần |", "| --- | --- |"]
        rows += [f"| {c} | {n} |" for c, n in sorted(self.refusals.items(), key=lambda x: -x[1])]
        rows += ["\n| lần ngắt người dùng | số lần |", "| --- | --- |"]
        rows += [f"| {k} | {n} |" for k, n in sorted(self.interruptions.items())]
        rows += ["\n| pha | phút | USD |", "| --- | --- | --- |"]
        rows += [f"| {p} | {s / 60:.1f} | {u:.4f} |" for p, (s, u) in self.per_phase.items()]
        return rows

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
            f"\nTiền: {'?' if usd is None else f'{usd:.4f}'} USD · "
            f"token: {tokens} (cộng khi hết lượt) · "
            f"thời gian: {self.clock() - self.started:.0f}s · Run: {len(self.runs)} · "
            f"Look: {len(self.looks)}",
            f"Run bị giữ lại: {self.runs_held} · chạy lại: {self.retries} · chi phí chạy lại: "
            f"{self.retry_tokens} token, {self.retry_usd:.4f} USD, {self.retry_ms / 1000:.1f}s",
            f"Tiếp tục: {self.meter.extra.get('continues', 0)} lần · chi phí: "
            f"{self.meter.extra.get('continue_tokens', 0)} token, "
            f"{self.meter.extra.get('continue_usd', 0.0):.4f} USD",
            "Thời gian tool (số lần, tổng, lâu nhất): "
            + (
                "; ".join(
                    f"{name} {len(took)}×, {sum(took):.2f}s, {max(took):.2f}s"
                    for name, took in sorted(self.tool_seconds.items())
                )
                or "-"
            ),
            *self.counts(),
        ]
        text = "\n".join(rows)
        self.out(text)
        with self.path.open("a", encoding="utf-8") as sink:
            sink.write(text + "\n")
        return text
