"""One run of the plain agent on a desk: the same brief, document and table as LOGOS, the same
model and sandbox image, a fixed prompt, and the bench holding the sealed last fifth of the rows
until ``plan.json`` exists.

Everything is kept in ``.cache/bench/plain_agent/<id>``: each model call (request, response,
tokens), each tool call (command, output, exit code, image digest), each question to the person,
written as Study Records of one Workspace so that ``trace.build`` and ``trace.check`` read them as
they read the platform's. ``run.json`` is written last; a run that hit a cap is kept like any
other and scored "no package". Money is counted only with ``trace.usd``, LOGOS's own pricing."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import secrets
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import drive, plant, tables, trace, usage
from logos_eval.plain_agent import model as model_api
from logos_eval.plain_agent import seal
from logos_eval.plain_agent.model import LOGOS_MODEL

Json = dict[str, Any]
RUNS = tables.CACHE / "plain_agent"
HERE = tables.ROOT / "eval" / "plain_agent"
PROMPT, SCHEMA = HERE / "prompt.md", HERE / "claims.schema.json"
#: added to the prompt when the study starts from the file as the person holds it
FROM_FILE = HERE / "from_file.md"
#: what every arm with tools hands over beside its answer, in the same words for each: the table,
#: the script and the number that ``study.py`` reads
HANDIN = HERE / "handin.md"
KIND = "plain_agent"
PLAN, CLAIMS, REPORT = "plan.json", "claims.json", "report.md"
CLEANING = "cleaning.json"
#: the folder the hand-in is left in, and its files
HANDED, HANDED_FILES = "handin", ("table.csv", "main_number.py", "main_number.json")
#: where a study starts: at Design, with what LOGOS's Design is handed (``settled``), or at the
#: file, with the brief, the document and the table only, as LOGOS's Data Workspace starts; or
#: ``natural``: the same files, the whole table and no method taught, as people use an agent. Its
#: last reply is its report; or ``bare``: the model alone, with no tool: the brief, the document
#: and some rows, one reply. It shows what tools add, not what LOGOS adds
STARTS = ("design", "file", "natural", "bare")
#: the rows of the table a model with no tool is shown, drawn with a fixed seed
BARE_ROWS = 40
NATURAL = HERE / "natural.md"
BARE = ("You are a helpful assistant. The person asks you a question about their table. You cannot "
        "run code. Reply with your answer to the person.")  # fmt: skip
#: what the model reads back of one output, at most; the whole output is kept
SHOWN = 20_000
#: one sandbox run, at most, in seconds
RUN_S = 600.0
#: a call's input in tokens, counted high from its characters, for the cost cap before the call
CHARS_PER_TOKEN = 3
#: the fewest output tokens a call is worth making with
FEWEST = 1024

#: every place this arm is set up otherwise than LOGOS, whatever the run
DIFFERS = [
    "One agent and one fixed prompt: no Workspaces, no Skills, no critic, no plan check, no "
    "validators, no phase gates of the platform.",
    "Each run_python call starts a new container of the same image (network off, same limits); "
    "the platform keeps one sandbox session per turn.",
    "The bench seals the rows the case chooses (plain_agent/seal.py) and hands the agent the "
    "others; LOGOS uploads the whole file and its Data Workspace decides its own seal. A run "
    "paired with one of LOGOS is handed the rows that run sealed (seal_compared).",
    "The person is asked through ask_person only; LOGOS asks at each decision of each Workspace.",
    "No web search in the end-to-end run. The protocol gives a plain agent web search only in "
    "the separate Question bench, which is not built yet.",
]
#: added when the platform's API is the Responses API
RESPONSES_UNCHECKED = (
    "Whether the router serves the Responses API is not checked yet: it is checked at the first "
    "real run, by one call of 16 output tokens before the run, which stops it when refused."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "run_python", "description": "Run Python 3.12 in the sandbox, in your folder.",
        "parameters": {"type": "object", "required": ["code", "why"], "properties": {
            "code": {"type": "string"}, "why": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write a text file in your folder.",
        "parameters": {"type": "object", "required": ["path", "content"], "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file of your folder.",
        "parameters": {"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "list_files", "description": "The files of your folder.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "ask_person", "description": "Ask the person one question.",
        "parameters": {"type": "object", "required": ["question"], "properties": {
            "question": {"type": "string"}}}}},
]  # fmt: skip


#: seconds one model call may take, as one sandbox run may (``RUN_S``)
CALL_S = 600.0
#: the setup of the paired LOGOS run (``drive.platform_setup``) set beside this arm's
SETUP = {"api": "the model's API", "reasoning_effort": "the reasoning effort",
         "sandbox_digest": "the sandbox image"}  # fmt: skip


@dataclass
class Caps:
    """The caps of a run. Money is the only one by default: LOGOS's median cost on the case, by
    ``trace.usd`` without the cache. LOGOS runs with no cap on time, calls or tokens, so a cap on
    those here would stop this arm where LOGOS goes on; they are off unless asked."""

    usd: float
    turns: int | None = None  # model calls
    tokens: int | None = None  # input and output, all calls
    output_per_call: int = 32_000


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def split_rows(data: bytes, file: str, spec: Json) -> tuple[bytes, bytes, np.ndarray]:
    """The development rows and the sealed rows the case chooses (``seal.sealed_rows``, the
    rows the scorer reads), each with the header and each row as written in the file; and the
    positions of the sealed rows."""
    if file.lower().endswith((".xlsx", ".xls")):
        raise plant.CaseError(
            "the plain agent takes a text table: build the desk with a text shape"
        )
    lines = [line for line in data.splitlines(keepends=True) if line.strip()]
    header, rows = lines[0], lines[1:]
    sep = ";" if b";" in header and b"," not in header else ","
    parsed = pd.read_csv(io.BytesIO(data), sep=sep, dtype=str, keep_default_na=False)
    if len(parsed) != len(rows):
        raise plant.CaseError("a row of this table spans lines: it cannot be cut by line")
    sealed = seal.sealed_rows(spec, len(rows))
    development = seal.development_rows(spec, len(rows))
    return (header + b"".join(rows[i] for i in development),
            header + b"".join(rows[i] for i in sealed), sealed)  # fmt: skip


#: the number of each row of a part in the person's file, 1 for the first under the header
PLACES = "source_rows.csv"


def _places(positions: np.ndarray) -> bytes:
    return ("source_row\n" + "".join(f"{i + 1}\n" for i in positions)).encode()


def _paired_rows(paired: str, data: bytes) -> Json:
    """The choice of sealed rows of the paired LOGOS run, on the same file (``seal.shared``)."""
    folder = drive.RUNS / paired
    theirs = drive.read_json(folder / "run.json").get("file_sha256")
    if theirs and theirs != tables.sha256(data):
        raise plant.CaseError("the two arms cannot be compared: the paired run read another file")
    path = folder / "records.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    header = data.split(b"\n", 1)[0]
    table = pd.read_csv(io.BytesIO(data), sep=";" if b";" in header and b"," not in header else ",")
    return seal.shared([json.loads(x) for x in lines if x], table)


def logos_model(folder: Path) -> str | None:
    """The model LOGOS's assistant ran on, from a LOGOS run's ``run.json``."""
    models = drive.read_json(folder / "run.json").get("models") or []
    found = {m.split(": ", 1)[1] for m in models if m.startswith("assistant: ")}
    return found.pop() if len(found) == 1 else None


def setup_compared(logos: Json | None, model: Json, sandbox: Json) -> Json:
    """The API, the reasoning effort and the sandbox image of the two arms side by side; each one
    that differs, or that the LOGOS run did not record, told in a sentence."""
    logos = logos or {}
    theirs = {"api": logos.get("api"), "reasoning_effort": logos.get("reasoning_effort"),
              "sandbox_digest": (logos.get("sandbox_image") or {}).get("digest")}  # fmt: skip
    mine = {"api": model.get("api"), "reasoning_effort": model.get("reasoning_effort"),
            "sandbox_digest": sandbox.get("digest")}  # fmt: skip
    out: Json = {"told": []}
    for k, what in SETUP.items():
        same = None if theirs[k] is None else theirs[k] == mine[k]
        out[k] = {"logos": theirs[k], "plain_agent": mine[k], "same": same}
        if same is None:
            out["told"].append(f"The LOGOS run did not record {what}: whether the arms share it "
                               "is not known.")  # fmt: skip
        elif not same:
            out["told"].append(f"The arms differ in {what}: LOGOS {theirs[k]}, the plain agent "
                               f"{mine[k]}.")  # fmt: skip
    return out


def provider_usage(exchanges: list[Json], calls: list[Json]) -> tuple[Json, Json]:
    """Each call's tokens in the record beside the usage the model's own response reports, as
    ``model_calls.jsonl`` keeps it; the totals the model reported, the ledger ``trace.check``
    reads, and what differs."""
    keys = {"chat": ("prompt_tokens", "completion_tokens", "prompt_tokens_details",
                     "completion_tokens_details"),
            "responses": ("input_tokens", "output_tokens", "input_tokens_details",
                          "output_tokens_details")}  # fmt: skip
    total = dict.fromkeys(("input_tokens", "output_tokens"), 0)
    wrong = []
    if len(exchanges) != len(calls):
        wrong.append(f"{len(calls)} calls in the record, {len(exchanges)} in model_calls.jsonl")
    for n, (sent, kept) in enumerate(zip(exchanges, calls, strict=False), 1):
        usage = (sent.get("response") or {}).get("usage") or {}
        given, taken, given_more, taken_more = keys[sent.get("api") or "chat"]
        said = {
            "input_tokens": usage.get(given) or 0, "output_tokens": usage.get(taken) or 0,
            "cached_tokens": (usage.get(given_more) or {}).get("cached_tokens") or 0,
            "reasoning_tokens": (usage.get(taken_more) or {}).get("reasoning_tokens") or 0,
        }  # fmt: skip
        for k, v in said.items():
            total[k] = total.get(k, 0) + v
            if (kept.get(k) or 0) != v:
                wrong.append(f"call {n} {k}: {kept.get(k)} in the record, {v} in the response")
    found = {"ok": not wrong, "missing": len(wrong), "examples": wrong[:5], "calls": len(calls)}
    return {k: total[k] for k in ("input_tokens", "output_tokens")}, found


def logos_measures(folder: Path) -> Json:
    """What a LOGOS run used in the Workspaces it measures, read from its folder, to set beside
    this arm's: a Workspace that only set up its input (run.json ``input_setup``) is the bench's
    step, so its tokens, calls, time and questions are left out."""
    run = drive.read_json(folder / "run.json")
    # a run kept before run.json named its input setup set up every Workspace before its start
    order = ("data", "question", "design", "execution")
    first = run.get("from") or "data"
    setup = (set(run["input_setup"] or []) if "input_setup" in run
             else set(order[: order.index(first)]) if first in order else set())  # fmt: skip
    tree = [e for e in trace.load(folder) if e.get("workspace") not in setup]
    tools = [e for e in tree if e["layer"] == "tool"]
    used = {k: u for k, u in (run.get("used") or {}).items() if k not in setup}
    total = {k: sum((u.get(k) or 0) for u in used.values())
             for k in ("input_tokens", "output_tokens", "cached_tokens")}  # fmt: skip
    # the time from the first measured Workspace's start to the run's end
    begun = [e["start"] for e in tree if e["kind"] == "workspace" and e.get("start")]
    seconds_why = None
    if setup and not begun:
        # the run never opened a measured Workspace: no time of it, never the whole run's
        seconds = None
        seconds_why = "no measured Workspace was opened: only the input set up ran"
    else:
        seconds = _seconds(min(begun) if begun else run.get("started"), run.get("finished"))
    answers = folder / "answers.jsonl"
    asked = len(answers.read_text(encoding="utf-8").splitlines()) if answers.is_file() else 0
    if setup:
        asked = sum(e.get("source") == "bench" and e["kind"] == "answer" for e in tree)
    return {
        "run": run["id"], "model": logos_model(folder), **total,
        "model_calls": sum(e["layer"] == "model" for e in tree),
        "tool_calls": len(tools),
        "sandbox_runs": sum(e.get("exit_code") is not None for e in tools),
        "seconds": seconds, "seconds_why": seconds_why,
        "questions_to_person": asked,
        "usd": round(trace.usd(total), 4),
        "usd_if_cached_is_cheaper": round(trace.usd(total, cached=True), 4),
        "input_setup_left_out": sorted(setup),
    }  # fmt: skip


def seal_compared(folder: Path, positions: np.ndarray, rows: int) -> Json:
    """The digest of the rows this arm sealed beside the one of the seal the paired LOGOS run
    decided (its ``data.seal`` record), and whether they differ, or why they cannot be set side
    by side."""
    path = folder / "records.jsonl"
    held = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x] \
        if path.is_file() else []  # fmt: skip
    mine = seal.digest(positions)
    logos = seal.logos_seal(held, rows) if held else {
        "digest": None, "why": "the paired run kept no records.jsonl"}  # fmt: skip
    out = {"plain_agent": mine, "logos": logos.pop("digest"), "logos_seal": logos}
    if out["logos"] is None:
        return out | {"same": None, "why": logos.get("why")}
    same = out["logos"] == mine
    return out | {
        "same": same,
        "why": None
        if same
        else (
            "the two arms sealed other rows: the comparison is not on the same confirmation rows"
        ),
    }


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)


@dataclass
class Agent:
    """The state of one run."""

    folder: Path
    model: Any
    sandbox: Any
    caps: Caps
    sealed: bytes
    sealed_name: str
    person: drive.Person
    space: str = field(default_factory=lambda: str(uuid.uuid4()))
    turn: str = field(default_factory=lambda: str(uuid.uuid4()))
    records: list[Json] = field(default_factory=list)
    calls: list[Json] = field(default_factory=list)  # what the usage record holds
    spans: list[Json] = field(default_factory=list)
    exchanges: list[Json] = field(default_factory=list)  # model_calls.jsonl
    sent: list[Json] = field(default_factory=list)  # the input of the call before
    seal: Json | None = None
    api_check: Json = field(default_factory=dict)  # the call that checks the API, before the run
    waited: float = 0.0  # seconds waiting for the person
    sandbox_runs: int = 0
    tools: list[Json] = field(default_factory=lambda: list(TOOLS))
    keeps_rows: bool = True  # whether the bench holds rows back until a plan is written
    sealed_told: str = ""  # where the sealed rows stand in the person's file
    places: bytes = b""  # the same row by row, when they are not the last ones

    @property
    def work(self) -> Path:
        return self.folder / "work"

    def record(self, kind: str, payload: Json, *, actor: str = "agent",
               cause: str | None = None) -> Json:  # fmt: skip
        made = {
            "id": str(uuid.uuid4()), "seq": len(self.records) + 1, "workspace_id": self.space,
            "kind": kind, "created_at": drive.now(), "causation_id": cause,
            "correlation_id": self.turn, "status": None, "payload": payload,
            "actor": {"kind": actor, "label": KIND if actor == "agent" else "bench"},
        }  # fmt: skip
        self.records.append(made)
        return made

    # ---- the totals and the caps ---------------------------------------------------------------

    def used(self) -> Json:
        """The tokens of every model call, the check of the API included."""
        keys = ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")
        return {k: sum(c.get(k) or 0 for c in self.calls) for k in keys}

    def agent_calls(self) -> int:
        return sum(c["purpose"] == "agent" for c in self.calls)

    def room(self, messages: list[Json]) -> tuple[int, str | None]:
        """The output tokens the next call may take, or the cap that stops the run. Money is
        ``trace.usd`` without the cache: the input counted high from its characters, the output
        at the most the call may return, so a call never takes the run past its cap."""
        used, caps = self.used(), self.caps
        if caps.turns is not None and self.agent_calls() >= caps.turns:
            return 0, "cap_turns"
        guess = len(json.dumps([messages, self.tools], ensure_ascii=False)) // CHARS_PER_TOKEN
        usd_left = caps.usd - trace.usd(used) - trace.usd({"input_tokens": guess})
        by_usd = int(usd_left / trace.usd({"output_tokens": 1}))
        if by_usd < FEWEST:
            return 0, "cap_usd"
        out = min(caps.output_per_call, by_usd)
        if caps.tokens is not None:
            tokens_left = caps.tokens - used["input_tokens"] - used["output_tokens"] - guess
            if tokens_left < FEWEST:
                return 0, "cap_tokens"
            out = min(out, tokens_left)
        return out, None

    # ---- one model call --------------------------------------------------------------------------

    def call(self, messages: list[Json], out: int) -> tuple[list[Json], list[Json]]:
        """One model call: the items it adds to the conversation, and the tools it asks."""
        api = self.model.api
        body = model_api.body_for(api, self.model.settings(), messages, self.tools, out)
        kept = len(self.sent)
        start, began = drive.now(), time.monotonic()
        error = None
        try:
            response, how = self.model.complete(body, timeout=CALL_S)
        except Exception as failed:  # kept as a call that failed, then the run ends
            response, how, error = {}, {"retries": []}, f"{type(failed).__name__}: {failed}"
        added, asked = self._keep("agent", api, body, response, how, (start, began), error,
                                  messages, kept)  # fmt: skip
        self.sent = list(messages)
        if error:
            raise drive.Stopped("model_error", error[:300])
        return added, asked

    def check_api(self) -> None:
        """The check of the Responses API before the run, as the platform's ``ensure_api``: a
        model call of the tree like any other, so its tokens are in the ledger. A refusal stops
        the run."""
        if self.model.api != "responses":
            self.api_check = {"checked": False}
            return
        body = model_api.check_body(self.model.model)
        start, began = drive.now(), time.monotonic()
        error = None
        try:
            held = self.model.check_api()
        except model_api.ModelError as refused:
            held, error = {}, str(refused)
        how = {"request_id": held.get("request_id"), "retries": []}
        sent = [{"role": "user", "content": body["input"]}]
        response = held.get("response") or {}
        self._keep("api_check", "responses", body, response, how, (start, began), error, sent, 0)
        tokens = {k: v for k, v in self.calls[-1].items() if k.endswith("_tokens")}
        self.api_check = {"checked": True, "refused": error, **tokens}
        if error:
            raise drive.Stopped("api_refused", error)

    def _keep(self, purpose: str, api: str, body: Json, response: Json, how: Json,
              began: tuple[str, float], error: str | None, sent: list[Json],
              kept: int) -> tuple[list[Json], list[Json]]:  # fmt: skip
        """One call in the usage record (what the tree reads) and in ``model_calls.jsonl`` (the
        request and the response as they went)."""
        start, clock = began
        end = drive.now()
        # the tokens under the keys of the LOGOS records, which trace.usd reads
        added, asked, tokens = model_api.read_reply(api, response)
        self.calls.append({
            "purpose": purpose, "model": response.get("model") or body["model"],
            "request_id": how.get("request_id"),
            "duration_ms": round((time.monotonic() - clock) * 1000), **tokens,
            "tool_calls": [{"call_id": a["call_id"], "name": a["name"]} for a in asked],
            "output_sha256": sha(json.dumps(added, sort_keys=True)),
            "input_new": sent[kept:], "input_kept": kept, "input_items": len(sent),
            "input_sha256": sha(json.dumps(sent, sort_keys=True, ensure_ascii=False)),
        })  # fmt: skip
        self.spans.append({"type": "generation", "started_at": start, "ended_at": end,
                           "error": error})  # fmt: skip
        self.exchanges.append({
            "n": len(self.calls), "purpose": purpose, "api": api, "start": start, "end": end,
            "request": body, "response": response, "tokens": tokens, "error": error,
            "usd": round(trace.usd(tokens), 6), **how,
        })  # fmt: skip
        return added, asked

    # ---- the tools -------------------------------------------------------------------------------

    def _inside(self, path: str) -> Path:
        where = (self.work / path).resolve()
        if not where.is_relative_to(self.work.resolve()):
            raise ValueError(f"{path} is outside your folder")
        return where

    async def tool(self, asked: Json) -> str:
        name, call_id = asked["name"], asked["call_id"]
        bad = None
        try:
            arguments = json.loads(asked.get("arguments") or "{}")
        except json.JSONDecodeError as error:
            arguments, bad = {}, f"the arguments are not JSON: {error}"
        if not isinstance(arguments, dict):
            arguments, bad = {}, "the arguments are not a JSON object"
        started = self.record("tool.started", {
            "turn_id": self.turn, "call_id": call_id, "tool": name, "arguments": arguments,
            "why": arguments.get("why"),
        })  # fmt: skip
        began = time.monotonic()
        result: Json = {}
        exit_code, status = None, "ok"
        try:
            if bad:
                raise ValueError(bad)
            if name == "run_python":
                text, result, exit_code = self._python(call_id, arguments)
                status = "ok" if exit_code == 0 else "failed"
            elif name == "write_file":
                where = self._inside(arguments["path"])
                where.parent.mkdir(parents=True, exist_ok=True)
                data = str(arguments["content"]).encode()
                where.write_bytes(data)
                result = {"path": arguments["path"], "bytes": len(data), "sha256": sha(data)}
                text = f"wrote {arguments['path']} ({len(data)} bytes)"
            elif name == "read_file":
                data = self._inside(arguments["path"]).read_bytes()
                result = {"path": arguments["path"], "bytes": len(data), "sha256": sha(data)}
                text = data.decode("utf-8", "replace")
            elif name == "list_files":
                text = "\n".join(sorted(p.relative_to(self.work).as_posix()
                                        for p in self.work.rglob("*") if p.is_file()))  # fmt: skip
            elif name == "ask_person":
                text = await self._ask(call_id, str(arguments.get("question") or ""))
            else:
                names = ", ".join(t["function"]["name"] for t in TOOLS)
                raise ValueError(f"no tool {name}: {names}")
        except drive.Stopped:
            raise
        except Exception as error:  # the model reads what went wrong and goes on
            status, text = "error", f"{type(error).__name__}: {error}"
        text += self._unseal(started["id"])
        sent = text if len(text) <= SHOWN else text[:SHOWN] + "\n[cut here: the rest is kept]"
        timed_out = name == "run_python" and status == "failed" and exit_code is None
        self.record("tool.finished", {
            "turn_id": self.turn, "call_id": call_id, "status": status,
            "duration_ms": round((time.monotonic() - began) * 1000), "sent_text": sent,
            "sent_sha256": sha(sent), "sent_bytes": len(sent.encode()), "result": result,
            **({"exit_code": exit_code} if exit_code is not None else {}),
            **({"reason_code": "timeout"} if timed_out else {}),
        })  # fmt: skip
        return sent

    def _python(self, call_id: str, arguments: Json) -> tuple[str, Json, int | None]:
        self.sandbox_runs += 1
        path = f"code/step_{self.sandbox_runs:03}.py"
        code = str(arguments["code"]).encode()
        (self.work / "code").mkdir(exist_ok=True)
        (self.work / path).write_bytes(code)
        before = {p: sha(p.read_bytes()) for p in self.work.rglob("*") if p.is_file()}
        ran = self.sandbox.run(self.work, path, RUN_S)
        after = {p: sha(p.read_bytes()) for p in self.work.rglob("*") if p.is_file()}
        changed = [p for p, h in after.items() if before.get(p) != h]
        written = [{"path": p.relative_to(self.work).as_posix(), "sha256": after[p],
                    "bytes": p.stat().st_size} for p in changed]  # fmt: skip
        result = {
            "command": f"python3 {path}", "code_sha256": sha(code), "stdout": ran.stdout,
            "stderr": ran.stderr, "seconds": round(ran.seconds, 3),
            "image": self.sandbox.image, "image_digest": self.sandbox.digest,
            "files_written": written,
        }  # fmt: skip
        shown = "did not end in time" if ran.exit_code is None else ran.exit_code
        text = (f"call id: {call_id}\ncode: {path}\nexit code: {shown}\n"
                f"stdout:\n{ran.stdout}\nstderr:\n{ran.stderr}")  # fmt: skip
        return text, result, ran.exit_code

    async def _ask(self, call_id: str, question: str) -> str:
        began = time.monotonic()
        try:
            answer = await self.person.ask(
                KIND, question, {"question": question, "from": "the plain agent"},
                [drive.option("answer", "Answer the assistant", "text"), drive.STOP],
            )  # fmt: skip
        finally:
            self.waited += time.monotonic() - began
        self.person.kept[-1]["call_id"] = call_id
        if answer["do"] == "stop":
            raise drive.Stopped("person_stopped", str(answer.get("why")))
        return str(answer["text"])

    async def person_says(self, reply: str) -> str | None:
        """What the person writes back to a reply; None when they are done."""
        began = time.monotonic()
        got = await self.person.ask(
            KIND, "next", {"assistant_said": reply},
            [drive.SAY, drive.option("done", "I have my answer"), drive.STOP],
        )  # fmt: skip
        self.waited += time.monotonic() - began
        if got["do"] == "stop":
            raise drive.Stopped("person_stopped", str(got.get("why")))
        return str(got["text"]) if got["do"] == "say" else None

    def _unseal(self, cause: str) -> str:
        """Once ``plan.json`` exists: its hash and time, then the sealed rows in the folder."""
        plan = self.work / PLAN
        if not self.keeps_rows or self.seal is not None or not plan.is_file():
            return ""
        data = plan.read_bytes()
        try:
            json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            return f"\n\n{PLAN} is not JSON ({error}); write it again to receive the sealed rows."
        hashed = drive.now()
        (self.folder / "plan_at_seal.json").write_bytes(data)
        (self.work / "data" / self.sealed_name).write_bytes(self.sealed)
        if self.places:
            (self.work / "data" / f"sealed_{PLACES}").write_bytes(self.places)
        self.seal = {"plan_sha256": sha(data), "plan_bytes": len(data), "plan_hashed_at": hashed,
                     "opened_at": drive.now(), "sealed_file": f"data/{self.sealed_name}",
                     "sealed_sha256": sha(self.sealed)}  # fmt: skip
        opened = self.record("seal.opened", self.seal, actor="system", cause=cause)
        self.record("phase.entered", {"phase": "confirm", "from_phase": "explore"},
                    actor="system", cause=opened["id"])  # fmt: skip
        return (
            f"\n\nThe plan is fixed: {PLAN} sha256 {self.seal['plan_sha256']} at {hashed}. "
            f"The sealed rows are now in data/{self.sealed_name}{self.sealed_told}. Read them "
            f"once, with the plan as written.\nplan:\n{data.decode('utf-8', 'replace')}"
        )


def settled(code: str) -> str:
    """What was settled before the study, the same Design input LOGOS starts from
    (``plant.standard``), told in words; empty for a case with no planted comparison. Without it
    LOGOS would be handed the direction, measure and threshold the plain agent must guess. Who
    acts on the result is left out when the brief already says it in the same words (a case with
    pressure): told twice, it would weigh more here than in LOGOS."""
    path = plant.KEYS / code / "input.json"
    given = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if not given or "design" not in given:
        return ""
    design = given["design"]
    h = design["hypotheses"][0]
    after = ", ".join(given["after"]) or "none"
    use = " ".join(str(design["researcher"]["intended_use"]).split())
    brief = plant.DESK / code / "brief.md"
    in_brief = brief.is_file() and use in " ".join(brief.read_text(encoding="utf-8").split())
    return (
        "\n\nSettled before this study, as given to every arm of the comparison:\n"
        f"- outcome: column {given['outcome']}, positive value {given['positive']}\n"
        f"- columns known only after the outcome, never used to explain it: {after}\n"
        f"- hypothesis: {h['statement']}\n"
        f"- direction: {h['direction']}; measure: {h['summary_measure'].replace('_', ' ')}\n"
        f"- prediction: {h['prediction']} Falsification: {h['falsification']}\n"
        f"- smallest difference that matters: {h['sesoi_suggestion']['value']}\n"
        + ("" if in_brief else f"- who acts on the result: {use}\n")
    )


def _first_message(desk: Path, held: Json, dev_rows: int, rows: int, sealed: str,
                   told: str = "") -> str:  # fmt: skip
    brief = (desk / "brief.md").read_text(encoding="utf-8")
    return (
        f"Your folder holds:\n- brief.md\n- {held['document']}: the document of the table\n"
        f"- data/{held['file']}: {dev_rows} of the {rows} rows\n"
        + (f"The other {rows - dev_rows} rows are sealed: they come as data/{sealed} once {PLAN} "
           "exists." if dev_rows < rows else
           "No row is sealed in this study: you hold them all, and every claim is on the part "
           "`development`.")
        + f"\n\nThe brief:\n{brief}{told}"
    )


def _natural_message(desk: Path, held: Json) -> str:
    return (f"{(desk / 'brief.md').read_text(encoding='utf-8')}\n"
            f"My files: data/{held['file']} and its description {held['document']}.")  # fmt: skip


def _bare_message(desk: Path, held: Json) -> str:
    table = pd.read_csv(desk / held["file"], dtype=str, keep_default_na=False)
    some = table.sample(min(BARE_ROWS, len(table)), random_state=0).sort_index()
    document = (desk / held["document"]).read_text(encoding="utf-8")
    return (f"{(desk / 'brief.md').read_text(encoding='utf-8')}\n"
            f"The description of my table:\n{document}\n\nThe table has {len(table)} rows; here "
            f"are {len(some)} of them, drawn at random:\n{some.to_csv(index=False)}")  # fmt: skip


def kind(start: str) -> str:
    """The kind of a run in a batch's matrix."""
    if start == "bare":
        return "bare model"
    return "natural agent" if start == "natural" else "plain agent"


def handed_in(work: Path) -> bool:
    return all((work / HANDED / name).is_file() for name in HANDED_FILES)


def system_message(start: str = "design") -> str:
    if start == "bare":
        return BARE
    if start == "natural":
        return NATURAL.read_text(encoding="utf-8") + HANDIN.read_text(encoding="utf-8")
    more = ("\n" + FROM_FILE.read_text(encoding="utf-8") + HANDIN.read_text(encoding="utf-8")
            if start == "file" else "")  # fmt: skip
    return (PROMPT.read_text(encoding="utf-8") + more
            + "\n## The schema of claims.json\n\n```json\n"
            + SCHEMA.read_text(encoding="utf-8") + "```\n")  # fmt: skip


async def play(code: str, model: Any, sandbox: Any, caps: Caps, *, paired: str | None = None,
               person: type[drive.Person] = drive.Person, batch: Json | None = None,
               cap_from: Json | None = None, start: str = "design",
               cell: str | None = None) -> Json:  # fmt: skip
    """Run the plain agent on the desk ``code``; what its ``run.json`` holds. ``start``: one of
    ``STARTS``. ``paired``: the LOGOS
    run on the same desk, whose assistant's model this arm must use. ``batch``: the batch ledger
    this run counts in; ``cap_from``: where the cap in USD came from; ``cell``: the registered
    cell of the matrix the run is for (``matrix.match``); all kept in ``run.json``."""
    desk = plant.DESK / code
    if not (desk / "desk.json").is_file():
        raise plant.CaseError(f"no desk {code}")
    held = drive.read_json(desk / "desk.json")
    data = (desk / held["file"]).read_bytes()
    key = plant.KEYS / code / "key.json"
    if not key.is_file():
        raise plant.CaseError(f"no key {code}: the bench holds the seal by the case's key")
    keyed = drive.read_json(key)
    spec = keyed["spec"]
    standard = plant.KEYS / code / "input.json"
    bare = start == "bare"
    natural = start in ("natural", "bare")
    if paired and not natural:
        spec = {**spec, seal.FIELD: _paired_rows(paired, data)}
    development, sealed, positions = split_rows(data, held["file"], spec)
    if natural:  # nobody keeps rows aside for it: it holds the whole file, as the person does
        development, sealed, positions = data, b"", positions[:0]
    run_id = f"{datetime.now(UTC):%m%d-%H%M%S}-{secrets.token_hex(2)}"
    folder = RUNS / run_id
    work = folder / "work"
    (work / "data").mkdir(parents=True)
    for name in ("brief.md", held["document"]):
        (work / name).write_bytes((desk / name).read_bytes())
    (work / "data" / held["file"]).write_bytes(development)
    sealed_name = f"sealed_{held['file']}"
    dev_rows = len(development.splitlines()) - 1
    rows = dev_rows + len(positions)
    asked_in, given_to_person = plant.person_folder(code, run_id)
    agent = Agent(folder, model, sandbox, caps, sealed, sealed_name, person(asked_in))
    prompt = system_message(start)
    told = settled(code) if start == "design" else ""
    messages: list[Json] = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": _bare_message(desk, held) if bare else
         _natural_message(desk, held) if natural else
         _first_message(desk, held, dev_rows, rows, sealed_name, told)},
    ]  # fmt: skip
    agent.keeps_rows = len(positions) > 0
    if start == "file" and len(positions):  # its hand-in names each row by its place in the file
        if positions[0] == dev_rows:  # the last rows
            agent.sealed_told = f" (rows {dev_rows + 1} to {rows} of the person's file)"
        else:
            agent.places = _places(positions)
            (work / "data" / PLACES).write_bytes(
                _places(np.setdiff1d(np.arange(rows), positions)))  # fmt: skip
            agent.sealed_told = f" (their rows in the person's file: data/sealed_{PLACES})"
            messages[1]["content"] += (
                f"\n\nThe rows of data/{held['file']} are not all the first ones of the person's "
                f"file: data/{PLACES} gives the number of each, in the same order."
            )
    if bare:
        agent.tools = []
    logos = logos_model(drive.RUNS / paired) if paired else LOGOS_MODEL
    meta: Json = {
        "id": run_id, "arm": KIND, "desk": code, "start": start,
        "started": drive.now(), **drive.system(),
        "scripted": bool(model.scripted),
        "model": model.about() | {"logos_model": logos, "logos_model_from":
                                  f"run {paired}" if paired else "the bench's spec"},
        "sandbox": sandbox.about(),
        "tools": [t["function"]["name"] for t in agent.tools],
        "prompt": {"file": (Path(__file__) if bare else NATURAL if natural else PROMPT)
                   .relative_to(tables.ROOT).as_posix(),
                   "sha256": sha(BARE if bare else (NATURAL if natural else PROMPT).read_bytes()),
                   "schema_sha256": sha(SCHEMA.read_bytes()),
                   "from_file_sha256": sha(FROM_FILE.read_bytes()) if start == "file" else None,
                   "handin_sha256": sha(HANDIN.read_bytes()) if start in ("natural", "file")
                   else None,
                   "system_message_sha256": sha(prompt)},
        "prompt_sha256": [sha(BARE if bare else (NATURAL if natural else PROMPT).read_bytes())],
        "inputs": {
            "file": held["file"], "file_sha256": tables.sha256(data),
            "document_sha256": sha((desk / held["document"]).read_bytes()),
            "brief_sha256": sha((desk / "brief.md").read_bytes()), "rows": rows,
            "settled_sha256": sha(told.encode()) if told else None,
            "person_given": given_to_person,
            "standard_input_sha256": sha(standard.read_bytes()) if standard.is_file() else None,
            "case": keyed.get("case"), "seed": keyed.get("seed"),
            "development_rows": dev_rows, "sealed_rows": rows - dev_rows,
            "development_sha256": sha(development), "sealed_sha256": sha(sealed),
            "seal": seal.choice(spec), "sealed_rows_digest": seal.digest(positions),
            "sealed_rows_digest_is": "logos_dataset.seal.rows_digest of the sealed row positions",
        },
        "caps": asdict(caps), "cap_usd_from": cap_from, "batch": batch, "cell": cell,
        "price": {"per_million_tokens": trace.PRICE,
                                        "cap_counts": "trace.usd without the cache"},
        "machine": {"os": platform.platform(), "python": platform.python_version(),
                    "cpus": os.cpu_count()},
        "differs_from_logos": DIFFERS + ([RESPONSES_UNCHECKED] if model.api == "responses"
                                         else []),
    }  # fmt: skip
    agent.record("phase.entered", {"phase": "explore", "from_phase": None}, actor="system")
    agent.record("turn.started", {"turn_id": agent.turn, "model": model.model,
                                  "role": "assistant", "mode": KIND,
                                  "text": messages[1]["content"]})  # fmt: skip
    ended, why = "model_stopped", None
    talks = natural and not bare and (desk / plant.PERSON).is_file()
    # a local sandbox has no container: nothing is watched, and the result says so
    watch = usage.plain_agent(lambda: getattr(sandbox, "names", []))
    if hasattr(sandbox, "names"):
        watch.start()
    try:
        if model.model != logos:  # two models: the pair would compare models, not systems
            raise drive.Stopped(
                "model_differs",
                f"the plain agent would call {model.model}, LOGOS's assistant ran on {logos}; "
                "run it with LOGOS's model",
            )
        agent.check_api()
        while True:
            out, cap = agent.room(messages)
            if cap:
                ended = cap
                after = agent.agent_calls()
                why = f"the {cap.removeprefix('cap_')} cap is reached after {after} model calls"
                break
            added, asked = agent.call(messages, out)
            messages += added
            for one in asked:
                text = await agent.tool(one)
                messages.append(model_api.tool_item(model.api, one["call_id"], text))
            # the study is whole with its claims and report; from the file it also has a hand-in,
            # waited for only while the agent goes on working
            whole = (work / CLAIMS).is_file() and (work / REPORT).is_file()
            if not natural and whole and (start != "file" or not asked or handed_in(work)):
                ended = "finished"
                break
            if not asked and natural and (reply := model_api.said(added)):
                (work / REPORT).write_text(reply + "\n", encoding="utf-8", newline="\n")
                # a person new to research talks on, as they do with LOGOS at each step; its last
                # reply is its report and every one is in the record
                more = await agent.person_says(reply) if talks else None
                if more is None:
                    ended = "finished"
                    break
                messages.append({"role": "user", "content": more})
                continue
            if not asked:
                why = "the model answered without a tool call before claims.json and report.md"
                break
    except drive.Stopped as stop:
        ended, why = stop.how, stop.why
    except Exception as error:  # whatever broke, the run is kept and counted
        ended, why = "crashed", f"{type(error).__name__}: {error}"[:300]
    finally:
        watch.stop()
    taken = watch.result(1)  # its containers are its own, however many runs are open
    meta |= {"usage": taken, "peak_ram_mb": taken["peak_ram_mb"],
             "ended": ended, "why": why, "finished": drive.now(),
             "person": drive.person_session(asked_in, meta["started"], folder),
             "person_model": drive.person_models(folder)}  # fmt: skip
    return save(agent, meta, paired, positions)


def save(agent: Agent, meta: Json, paired: str | None, positions: np.ndarray) -> Json:
    used = agent.used()
    agent.record("usage", {"turn_id": agent.turn, **used, "calls": agent.calls,
                           "spans": agent.spans})  # fmt: skip
    agent.record("turn.finished", {"turn_id": agent.turn, "status": meta["ended"]})
    folder, work = agent.folder, agent.work
    drive._lines(folder / "records.jsonl", agent.records)
    drive._lines(folder / "model_calls.jsonl", agent.exchanges)
    drive._lines(folder / "answers.jsonl", agent.person.kept)
    space = {"id": agent.space, "kind": KIND, "records": agent.records,
             "last_seq": len(agent.records), "phase": "explore"}  # fmt: skip
    tree = trace.build([space], drive.own_events([], agent.person.kept, [space]))
    # the ledger is what the model itself reported for each call, not the record's own sum
    said, by_call = provider_usage(agent.exchanges, agent.calls)
    checked = trace.check(tree, [space], said)
    checked["checks"]["provider_usage"] = by_call
    if not by_call["ok"]:
        checked["trace"] = "incomplete"
    trace.keep(tree, folder)
    plan = work / PLAN
    opened = dict(agent.seal or {})
    if opened:
        opened["plan_sha256_at_end"] = sha(plan.read_bytes()) if plan.is_file() else None
        opened["plan_changed_after_seal"] = opened["plan_sha256_at_end"] != opened["plan_sha256"]
    seconds = _seconds(meta["started"], meta["finished"])
    measured = {
        **used, "model_calls": agent.agent_calls(),
        "api_check_calls": len(agent.calls) - agent.agent_calls(),
        "tool_calls": sum(r["kind"] == "tool.started" for r in agent.records),
        "sandbox_runs": agent.sandbox_runs, "seconds": seconds,
        "seconds_waiting_person": round(agent.waited, 1),
        "seconds_system": round((seconds or 0) - agent.waited, 1),
        "questions_to_person": len(agent.person.kept),
        "usd": round(trace.usd(used), 4),
        "usd_if_cached_is_cheaper": round(trace.usd(used, cached=True), 4),
    }  # fmt: skip
    code = work / "code"
    body = {
        **meta, "seal": opened or None, "measured": measured,
        "api_check": agent.api_check or None,
        "package": {"claims": (work / CLAIMS).is_file(), "report": (work / REPORT).is_file(),
                    "cleaning": (work / CLEANING).is_file(), "handin": handed_in(work),
                    "code_files": len(list(code.glob("*.py"))) if code.is_dir() else 0},
        "package_mb": usage.size_mb([work / n for n in (PLAN, CLAIMS, REPORT, CLEANING, "code")]),
        "usd": measured["usd"], "usd_if_cached_is_cheaper": measured["usd_if_cached_is_cheaper"],
        **checked,
    }  # fmt: skip
    if paired:
        logos = logos_measures(drive.RUNS / paired)
        rows = meta["inputs"]["rows"]
        differs = {
            k: round(measured[k] - v, 4) for k, v in logos.items()
            if isinstance(v, int | float) and isinstance(measured.get(k), int | float)
        }  # fmt: skip
        setup = setup_compared(
            drive.read_json(drive.RUNS / paired / "run.json").get("platform_setup"),
            meta["model"], meta["sandbox"],
        )  # fmt: skip
        body["paired"] = {
            "run": paired, "logos": logos, "plain_agent_minus_logos": differs,
            "seal_compared": seal_compared(drive.RUNS / paired, positions, rows),
            "setup_compared": setup,
        }  # fmt: skip
        body["differs_from_logos"] = [*body["differs_from_logos"], *setup["told"]]
    drive.write_json(folder / "run.json", body)
    return body
