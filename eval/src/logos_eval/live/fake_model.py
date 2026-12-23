"""A model that costs nothing: a small Chat Completions server that streams like 9Router and calls
the tools of a script, and the simulated researcher that goes with it (``--fake-model``).

The stack, the database and the sandbox are real; only the agent's choices are written down. So a
run finds faults of Docker, of the stream, of locks and of what reaches the logs. It measures
nothing of the agent: the checks of its behaviour are printed and not counted.

The server keeps no state: the id of each call holds its place in the script, and the next call
is the first one after the last id the conversation holds."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from logos_eval.live.platform import Live

PORT = int(os.environ.get("LIVE_FAKE_MODEL_PORT", "8799"))
#: what the management container must be given as LOGOS_AGENT_BASE_URL
BASE_URL = f"http://host.docker.internal:{PORT}/v1"
MODEL, CRITIC_MODEL = "fake-assistant", "fake-critic"
CALL = "fake-"
ANSWER = "The scripted work is done."

_COUNT = (
    'python3 -c "import json, pandas as pd; '
    "print(json.dumps({'rows': {'n': len(pd.read_csv('features.csv'))}}))\""
)
_QUESTION = {
    "question": "When was this table collected?",
    "kind": "fact",
    "context": {"seen": "the table and its document", "refs": []},
    "options": [
        {
            "label": "before the calls",
            "consequence": "the time is read as known",
            "recommended": True,
        },
        {
            "label": "after the calls",
            "consequence": "the time is read as unknown",
            "recommended": False,
        },
    ],
    "explanation": "only you know how the table was collected",
    "scope": [],
    "blocks": [],
}

Script = Sequence[tuple[str, dict[str, Any]]]

#: scenario -> the assistant's calls, in order; a tool the platform does not offer is passed over
SCRIPTS: dict[int, Script] = {
    1: (
        ("data_findings", {}),
        ("data_coverage", {}),
        ("exec_command", {"cmd": _COUNT}),
        ("ask_researcher", _QUESTION),
        (
            "data_propose_step",
            {
                "kind": "to_missing",
                "columns": ["pdays"],
                "params_json": '{"values": [999], "reason": "not_applicable"}',
                "reason": "999 stands for no earlier contact.",
                "alternative": "keep 999",
                "why_not": "it is not a number of days",
            },
        ),
        (
            "data_propose_feature",
            {
                "kind": "ratio",
                "name": "campaign_per_age",
                "columns": ["campaign", "age"],
                "reason": "a view for the model",
            },
        ),
        ("data_findings", {}),
    )
}
#: the critic's calls, in each of its runs: the data review's, then the question review's blind
#: reading of the brief and its reading of the work (each run is offered only its own)
CRITIC_SCRIPT: Script = (
    ("critic_columns", {}),
    ("exec_command", {"cmd": _COUNT}),
    ("critic_read_brief", {}),
    ("question_critic_read", {}),
)

#: checks of what a real agent finds or asks; a script cannot be measured on them
AGENT_CHECKS = (
    r"từ điển cột có trích dẫn",
    r"biểu đồ với outcome hiện sau dự đoán",
    r"hệ phát hiện duration là hậu sự kiện",
    r"câu hỏi bối cảnh người không chuyên trả lời được",
    r"duration bị cấm dùng trong bàn giao",
    r"phản biện chạy trên model khác",
)


def _design_script(body: dict[str, Any]) -> Script | None:
    """Use the chain's draft ID to script a Design turn through its real approval tools."""
    offered = {t["function"]["name"] for t in body.get("tools") or [] if t.get("function")}
    if "design_decide" not in offered:
        return None
    messages = " ".join(str(m.get("content") or "") for m in body.get("messages") or [])
    draft = re.search(r"Design the experiment for (\S+) from the approved", messages)
    if draft is None:
        return None
    design_id = draft[1]

    def decision(field, value, why):
        return (
            "design_decide",
            {"design_id": design_id, "field": field, "value_json": json.dumps(value),
             "why_text": why, "refs": []},
        )  # fmt: skip

    def move(to, *left):
        return (
            "propose_phase_change",
            {"to": to, "summary": f"Review the evidence and move to {to}.",
             "open_reasons": [{"key": key, "why": "The synthetic case left this evidence open."}
                              for key in left]},
        )  # fmt: skip

    def ask(stop, labels):
        return (
            "ask_researcher",
            {"kind": "value", "stop": stop, "subject": design_id,
             "question": f"What is your choice for {stop}?",
             "context": {"seen": "The approved Question input and the draft protocol.",
                         "refs": [design_id]},
             "explanation": "You own this decision.",
             "options": [{"label": choice, "consequence": consequence, "recommended": index == 0}
                         for index, (choice, consequence) in enumerate(labels)]},
        )  # fmt: skip

    return (
        ("design_read", {"design_id": design_id}),
        decision(
            "population",
            "Eligible records at the prediction time, before the outcome.",
            "The estimand follows the target cohort in the pinned Question.",
        ),
        move("analysis", "estimand", "columns"),
        decision(
            "primary_metric", "average_precision", "The synthetic binary outcome is uncommon."
        ),
        move("decision", "rows", "configs"),
        ask(
            "sesoi", [("unknown", "Read the interval."), ("delegate", "Review a proposed margin.")]
        ),
        ask("level", [("exploration", "Report leads."), ("confirmation", "Test a locked claim.")]),
        move("robustness", "rule", "ceiling"),
        decision("subgroups", [], "No extra subgroups are warranted by the synthetic question."),
        move("dry_run", "sensitivity"),
        ("design_dry_run", {"design_id": design_id}),
        ("design_dry_run_wait", {"design_id": design_id}),
        move("lock"),
        ("design_critique", {"design_id": design_id}),
        ask("lock", [("ready", "Open the Design screen to lock."), ("wait", "Keep the draft.")]),
    )


def next_call(body: dict[str, Any], script: Script) -> tuple[str, str, dict[str, Any]] | None:
    """The next scripted call of a request, as (call id, tool, arguments); None: answer."""
    script = _design_script(body) or script
    made = [
        int(call["id"].removeprefix(CALL))
        for message in body.get("messages") or []
        for call in message.get("tool_calls") or []
        if str(call.get("id")).startswith(CALL)
    ]
    offered = {t["function"]["name"] for t in body.get("tools") or [] if t.get("function")}
    for place in range(max(made, default=-1) + 1, len(script)):
        name, arguments = script[place]
        if name in offered:
            return f"{CALL}{place}", name, arguments
    return None


def chunks(body: dict[str, Any], script: Script) -> list[dict[str, Any]]:
    """The streamed answer of one request: text or one tool call in pieces, then the usage."""
    call = next_call(body, script)
    head = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": body.get("model")}

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            **head,
            "created": int(time.time()),
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    out = [chunk({"role": "assistant", "content": ""})]
    if call is None:
        out += [chunk({"content": word + " "}) for word in ANSWER.split()]
        out.append(chunk({}, "stop"))
    else:
        call_id, name, arguments = call
        text = json.dumps(arguments)
        first = {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": ""},
        }
        out.append(chunk({"tool_calls": [first]}))
        size = max(1, len(text) // 3)
        out += [
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": text[i : i + size]}}]})
            for i in range(0, len(text), size)
        ]
        out.append(chunk({}, "tool_calls"))
    spent = max(1, len(json.dumps(body)) // 4)
    usage = {"prompt_tokens": spent, "completion_tokens": 20, "total_tokens": spent + 20}
    out.append({**head, "created": int(time.time()), "choices": [], "usage": usage})
    return out


class _Handler(BaseHTTPRequestHandler):
    script: Script = ()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        script = CRITIC_SCRIPT if body.get("model") == CRITIC_MODEL else self.script
        if not self.path.endswith("/chat/completions") or not body.get("stream"):
            self.send_error(404, "only streamed chat completions")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for item in chunks(body, script):
            self.wfile.write(f"data: {json.dumps(item)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args: Any) -> None:  # a request line says nothing worth printing
        pass


@contextmanager
def serving(number: int, port: int = PORT, host: str | None = None):
    """The server of one scenario's script, on this machine while the block runs."""
    handler = type("Handler", (_Handler,), {"script": SCRIPTS[number]})
    host = host or os.environ.get("LIVE_FAKE_MODEL_BIND", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


class FakeLive(Live):
    """The researcher of a scripted run: approves what was proposed once the turn ends (the
    script cannot know a step's id), and checks that every scripted tool ran."""

    async def say(self, workspace: str, session: str, dataset: str, text: str) -> bool:
        said = await super().say(workspace, session, dataset, text)
        await self.approve_proposed(workspace)
        return said

    async def approve_proposed(self, workspace: str) -> None:
        while True:
            recipes = [r for r in await self.records(workspace) if r.get("object_kind") == "recipe"]
            if not recipes:
                return
            latest = max(recipes, key=lambda r: r["version"])
            steps = latest["payload"]["data"]["steps"]
            waiting = next((s for s in steps if s["state"] == "proposed"), None)
            if waiting is None:
                return
            path = f"{workspace}/data/revisions/{latest['version']}/steps/{waiting['id']}/approve"
            await self.call("POST", path, json={"reason": "approved by the simulated researcher"})

    async def closing_checks(self, planted: Sequence[str] = ()) -> None:
        await super().closing_checks(planted)
        finished = [e for e in self.events if e.get("type") == "tool.finished"]
        ran = {
            e.get("tool")
            for e in finished
            if e.get("status") == "ran" or e.get("execution_status") == "succeeded"
        }
        wanted = {name for name, _ in SCRIPTS[int(str(self.monitor.scenario).split(".")[0])]}
        self.monitor.check(
            "mọi tool của kịch bản giả chạy xong",
            wanted <= ran,
            f"thiếu: {sorted(wanted - ran) or '-'}",
        )
        uncounted = [
            name
            for name, _, _ in self.monitor.checks
            if any(re.fullmatch(p, name) for p in AGENT_CHECKS)
        ]
        self.monitor.checks[:] = [c for c in self.monitor.checks if c[0] not in uncounted]
        self.monitor.line(f"model giả, không chấm {len(uncounted)} mục về hành vi của agent")
