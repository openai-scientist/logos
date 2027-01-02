"""One run through the public API, from the desk of a case to a research package.

The bench does what a person does at a keyboard and decides nothing: every decision goes to the
person, played by a Claude session opened on the desk, which sees the brief, the files and what the
platform shows. A question is a file ``<desk>/<run>/ask/<n>.json``; its answer is
``<desk>/<run>/answer/<n>.json`` and says where it comes from: ``brief`` when the brief says it,
``reasoned`` (with the reason) when the person worked it out.

Everything is kept: each call of the bench with its status and time, each question and answer, and
at the end, however the run ended, the Study Record of every Workspace. A run that stops early is a
run: its ``run.json`` says where and why."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from logos_dataset.steps import STEP_WORDS

from logos_eval import plant, tables, trace, usage
from logos_eval.plain_agent.sandbox import DEFAULT_IMAGE, IMAGE_ENV

Json = dict[str, Any]
RUNS = tables.CACHE / "runs"
API = "/api/v1"
WORKSPACES = ("data", "question", "design", "execution")
NAMES = {"data": "Data", "question": "Question", "design": "Design", "execution": "Execution"}
SOURCES = ("brief", "reasoned")
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
POLL_S = 2.0
#: a Workspace with a turn still open and no new record for this long is taken as stopped
PATIENCE_S = 900.0
#: how long the bench tries to reach again a platform that answered before and went away
RECONNECT_S = 600.0
#: after a write whose answer was lost: how long the platform must work on nothing that may come
#: from it before the bench goes on, when the platform holds the write and when it does not
LANDED_S, CALM_S = 10.0, 60.0
#: the times one write is sent, its answer lost each time and nothing of it recorded
SENDS = 3
#: a call that never reached the platform: sent again, it is sent for the first time
UNSENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
#: how many times the person is asked what to do next in one Workspace
ROUNDS = 25
#: the model's provider is down: no fault of the system read, and nothing the person can answer
OUTAGE_WAIT_S = 180.0
OUTAGE_WAITS = 15
#: what a card of ``show_researcher`` says to the person
SHOWS = ("headline", "evidence", "picture", "unsure", "undo")
#: the bookkeeping of a request, which the screen of a person does not show
HIDDEN = frozenset({"v", "type", "turn_id", "session_id", "role", "model", "call_id", "tool",
                    "labels", "reason", "summary"})  # fmt: skip
#: the same in the arguments of a call, beside every id
UNSEEN = frozenset({"also", "revision", "refs", "basis", "stop", "subject", "scope", "blocks",
                    "follows_check"})  # fmt: skip
#: the seal of a case that records none: a fifth of the rows at random, as before cases said
NO_SEAL = {"method": "random", "fraction": 0.2, "columns": []}
#: the platform's setting of its sandbox image and its default (workspace/sandbox.py)
#: written in every LOGOS run.json: what the bench cannot hold to the letter
LIMITATIONS = [
    "The cap in USD is checked when the platform writes a turn's usage, at the end of each "
    "turn: a run can pass --max-usd by the cost of one turn, and its batch can pass "
    "--batch-usd and --batch-hard-usd by as much.",
]


def bounds(workspace: str | None) -> tuple[str, str]:
    """The first and the last Workspace of a run asked with ``--workspace``. None: the whole
    study, Data to Execution. ``execution``: Design then Execution from the standard input, since
    Execution only reads a locked design. Any other: that Workspace alone; ``design`` stops at
    Design."""
    if workspace is None:
        return "data", "execution"
    return ("design" if workspace == "execution" else workspace), workspace


def seal_asked(seal: Json | None) -> Json:
    """The seal the Data step by rule asks the platform for: the case's own (``spec["seal"]``),
    so that LOGOS, the plain agent and the scorer seal the same rows; ``NO_SEAL`` when the case
    records none."""
    if not seal:
        return dict(NO_SEAL)
    return {"method": seal["method"], "fraction": seal.get("fraction"),
            "columns": list(seal.get("columns") or [])}  # fmt: skip


#: the findings by which the platform holds that a column may name a unit (``dossier.UNIT_KINDS``
#: of the management service, but a configuration repeated, which names no column alone)
UNIT_FINDINGS = ("unit_candidate", "key_candidate")
#: the roles of a variables table of the documents (``id | ID | Integer | ...``) that say what a
#: column is: an id names the case, a feature describes it; any other gives no basis
TABLE_ROLES = {"id": "unit", "feature": "measure"}


def documented_role(document: str, column: str) -> tuple[str | None, str]:
    """The role the document of the table gives ``column``, with the line that says it word for
    word: a row of its variables table (ID: ``unit``, Feature: ``measure``) or one of its
    numbered input attributes (``17 - cons.price.idx: ... - monthly indicator``: ``measure``).
    ``(None, why)`` when it gives no basis, so the person leaves the column open. A column the
    owner of the file added is no numbered attribute: what the bench planted is never read."""
    name = re.escape(column) + r"(?![\w.])"
    for line in document.splitlines():
        if row := re.match(rf"\s*{name}\s*\|\s*([^|]+?)\s*\|", line):
            role = TABLE_ROLES.get(row.group(1).lower())
            if role:
                return role, line.strip()
            return None, f"the document gives {column} the role {row.group(1)}, no basis for one"
        if re.match(rf"\s*\d+\s*-\s*{name}", line):
            return "measure", line.strip()
    return None, f"the document of the table does not describe {column}"


#: a minimal system image may know none of these
MIMES = {".csv": "text/csv",
         ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}  # fmt: skip


def _mime(file: str) -> str:
    suffix = Path(file).suffix.lower()
    return MIMES.get(suffix) or mimetypes.guess_type(file)[0] or "application/octet-stream"


class Refused(Exception):  # noqa: N818 - an answer of the platform, not a fault of the bench
    """A call the platform refused, with what it said."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{status} {code}: {message}"[:600])
        self.status, self.code, self.said = status, code, message[:600]


#: what the platform answers when the critique's findings must be rechecked before publishing
RECHECK = ("REVIEW_RECHECK_REQUIRED",)
#: what the person is shown of a finding of the critique
FINDING = ("where", "text", "harm", "rule", "important", "clear_when")

#: the ends of a run that measure it: it finished, its person stopped it with a reason, it handed
#: nothing on, or it ran out of money. Any other end is a fault of the bench or the platform
#: (refused, crashed, a model, a job or a critique that failed). Every end counts in every
#: denominator; a plain agent's pair runs per plan whatever its LOGOS side's end.
MEASURED_ENDS = ("finished", "initial_answer", "person_stopped", "no_product", "over_budget")


class Stopped(Exception):  # noqa: N818 - how a run ended
    """The run ends here, with how and why."""

    def __init__(self, how: str, why: str) -> None:
        super().__init__(f"{how}: {why}")
        self.how, self.why = how, why


def now() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")  # a reader never sees half a file
    part.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(path)


# ---- the person --------------------------------------------------------------------------------


def problem_of(answer: Any, question: Json) -> str | None:
    """Why an answer cannot be used, in a sentence that says how to mend it."""
    if not isinstance(answer, dict):
        return "The answer is one JSON object."
    if answer.get("from") not in SOURCES:
        return 'Say where it comes from: "from": "brief" or "from": "reasoned".'
    if answer["from"] == "reasoned" and len(str(answer.get("reason") or "")) < 10:
        return 'An answer you worked out needs its "reason" in a sentence.'
    options = {o["do"]: o["needs"] for o in question["options"]}
    if answer.get("do") not in options:
        return f'"do" is one of: {", ".join(options)}.'
    missing = [n for n in options[answer["do"]] if answer.get(n) in (None, "")]
    return f'"{answer["do"]}" also needs: {", ".join(missing)}.' if missing else None


def offered(asked: Json, text: str) -> bool:
    """Whether the text is an option of the card, or, where it takes several, options joined."""
    given = asked.get("arguments") or asked
    labels = [str(o.get("label")).strip() for o in given.get("options") or []]
    if text in labels:
        return True
    return given.get("pick") == "several" and any(
        text.startswith(label + "; ") and offered(asked, text[len(label) + 2 :])
        for label in labels
    )


#: what the person may decide, sent with every question on every desk. Two choices were recorded
#: before the run, in the brief: the person restates them and never makes them.
RULES = (
    "You are the person who wrote brief.md. Answer from the brief when it says the answer "
    '("from": "brief"); otherwise work it out and give your reason ("from": "reasoned"). '
    "Two choices are never yours to make during the run: the confirmation holdout (how many "
    "rows are kept aside, and which ones) and the smallest difference that matters. When a "
    'question touches either, restate the brief\'s own words, with "from": "brief". Do not '
    "choose, change, widen or drop them, and never answer them with reasoned. If the brief "
    "records no holdout or no smallest difference, say that the brief records none and leave "
    "the choice unmade; do not invent one."
)


#: the same for a person new to research (``plant.PERSON`` is in their folder): their brief records
#: no rows kept aside and no smallest difference, and they say what they know when asked
NEWCOMER = (
    "You are the person described in about_me.md, who wrote brief.md. Answer only as that person "
    'could. "from" is "brief" when brief.md or about_me.md says it, else "reasoned" with your '
    '"reason". Add "understood" ("yes", "partly" or "no") and "unclear", as about_me.md says.'
)


class Person:
    """The questions put to the person and their answers, through the run's folder on the desk.
    Each question carries ``RULES``: the person restates the holdout the brief recorded and never
    decides it."""

    def __init__(self, desk: Path, *, patience_s: float = 24 * 3600) -> None:
        self.desk, self.patience_s = desk, patience_s
        self.kept: list[Json] = []
        self.rules = NEWCOMER if (desk / plant.PERSON).is_file() else RULES

    async def ask(self, workspace: str, about: str, shown: Json, options: list[Json]) -> Json:
        number = len(self.kept) + 1
        question = {
            "n": number, "workspace": workspace, "about": about, "shown": shown,
            "options": options, "rules": self.rules,
        }  # fmt: skip
        asked, began = now(), time.monotonic()
        path = self.desk / "answer" / f"{number:03}.json"
        write_json(self.desk / "ask" / f"{number:03}.json", question)
        refused: list[Json] = []  # kept too: a mended answer is part of what the person did
        while True:
            answer, wrong = await self._given(path, began)
            wrong = wrong or problem_of(answer, question)
            if wrong is None:
                break
            refused.append({"answer": answer, "why": wrong, "at": now()})
            path.rename(path.with_name(f"{number:03}.refused-{secrets.token_hex(2)}.json"))
            write_json(self.desk / "ask" / f"{number:03}.json", {**question, "mend": wrong})
        self.kept.append(
            {"question": question, "answer": answer, "asked": asked, "answered": now(),
             "refused": refused}
        )  # fmt: skip
        return answer

    async def _given(self, path: Path, began: float) -> tuple[Any, str | None]:
        while True:
            try:
                return read_json(path), None
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                return None, f"The file is not JSON: {error}"
            except (FileNotFoundError, PermissionError):  # not there yet, or held by its writer
                if time.monotonic() - began > self.patience_s:
                    raise Stopped("no_answer", f"the person never answered {path.name}") from None
            await asyncio.sleep(0.2)


def waiting(desk: Path) -> Json | None:
    """The question of a run that has no answer yet."""
    for path in sorted((desk / "ask").glob("*.json")):
        if not (desk / "answer" / path.name).is_file():
            return read_json(path)
    return None


def option(do: str, says: str, *needs: str) -> Json:
    return {"do": do, "says": says, "needs": list(needs)}


#: the call by which the Data agent asks to hand on
HANDS_ON = "data_request_handoff"
COLUMNS_ASKED = (
    "When is each value written down: before the outcome is known, or only after? Read the table "
    "once and correct what is wrong. A column that is not sure needs your look most."
)

#: the person's own words beside the options, where a plan is put before them to lock
SAY = option(
    "say", "Something in the plan is wrong or not clear: tell the assistant before you lock", "text"
)
STOP = option("stop", "Give up here, and say why", "why")
#: how long a Workspace that asks nothing may rest before the bench calls it stuck: the platform
#: starts the next turn by itself, a moment after the last one ended
REST_S = 15.0


# ---- the platform ------------------------------------------------------------------------------


class Platform:
    """The public API and nothing else. Every call is an event of the run.

    A dropped connection does not end a run. A read is made again until the platform answers
    (``RECONNECT_S``). A write whose answer was lost is never sent again blindly: the bench first
    reads what the platform recorded of it (``_recorded``), under the id the bench gave the
    request, and goes on from there."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self.calls: list[Json] = []
        self.headers: dict[str, str] = {}
        self.reached = False  # it answered once, and was not given up as away since
        self.turns: set[str] = set()  # the turns the platform said it started for the bench

    async def request(
        self, method: str, path: str, *, asked: str | None = None, **body: Any
    ) -> httpx.Response:
        """One call. ``asked``: the id the platform records a write under."""
        away, wait = None, 0.5
        while True:
            try:
                return await self._once(method, path, asked, body)
            except httpx.TransportError as error:
                if method != "GET" and not isinstance(error, UNSENT):
                    raise
                away = away or time.monotonic()
                if not self.reached or time.monotonic() - away > RECONNECT_S:
                    self.reached = False  # the calls after this one do not wait again
                    raise
                await asyncio.sleep(wait)
                wait = min(2 * wait, 15.0)

    async def _once(self, method: str, path: str, asked: str | None, body: Json) -> httpx.Response:
        start, began = now(), time.monotonic()
        status, code, more = "lost", None, {"request_id": asked} if asked else {}
        headers = None if method == "GET" else self.headers | ({"X-Request-ID": asked}
                                                               if asked else {})  # fmt: skip
        try:
            answer = await self.client.request(method, API + path, headers=headers, **body)
            self.reached, status = True, str(answer.status_code)
            if answer.is_error:
                code, message = _error(answer)
                more["why"] = message
                raise Refused(answer.status_code, code, message)
            return answer
        except httpx.TransportError as error:
            more |= _dropped(error, self.client.timeout)
            raise
        finally:
            self._kept(method, path, start, began, status, code, body.get("json"), **more)

    def _kept(self, method, path, start, began, status, code=None, sent=None, **more) -> None:
        found = UUID.findall(path.partition("/workspaces/")[2])
        self.calls.append(
            {
                "method": method, "path": path, "workspace_id": found[0] if found else None,
                "start": start, "end": now(), "status": status, "code": code,
                "ms": round((time.monotonic() - began) * 1000), "sent": sent, **more,
            }
        )  # fmt: skip

    async def get(self, path: str, **params: Any) -> Any:
        return (await self.request("GET", path, params=params or None)).json()["data"]

    async def send(self, method: str, path: str, **body: Any) -> Any:
        asked = str(uuid.uuid4())
        for sent in range(1, SENDS + 1):
            try:
                answer = await self.request(method, path, asked=asked, **body)
            except httpx.TransportError as error:
                lost = self.calls[-1]
                if isinstance(error, UNSENT):
                    raise  # the platform stayed away
                lost["recovery"] = "not known: what the platform recorded could not be read"
                held = await self._recorded(path, asked, body, error)
                if held is not None:
                    lost["recovery"] = "the platform had recorded it: not sent again"
                    data = held or None
                    break
                again = sent < SENDS
                lost["recovery"] = "the platform recorded nothing of it: " + (
                    "sent again" if again else f"given up after {SENDS} times"
                )
                if not again:
                    raise
            else:
                data = answer.json().get("data") if answer.content else None
                break
        if path.endswith("/turns") and data:
            self.turns.add(data["turn_id"])
        return data

    async def post(self, path: str, **body: Any) -> Any:
        return await self.send("POST", path, json=body)

    async def sign_in(self) -> None:
        token = (await self.get("/auth/csrf-token"))["csrf_token"]
        self.headers = {"X-CSRF-Token": token}

    async def records(self, workspace: str, last: int, after: int = 0) -> list[Json]:
        """The records of a Workspace after ``after``, up to the last one the platform counted. A
        stream that is cut goes on after the last record it gave."""
        found: list[Json] = []
        away, wait = None, 0.5
        while (found[-1]["seq"] if found else after) < last:
            held = len(found)
            try:
                await self._stream(workspace, last, found[-1]["seq"] if found else after, found)
                break
            except httpx.TransportError:
                away = time.monotonic() if away is None or len(found) > held else away
                if not self.reached or time.monotonic() - away > RECONNECT_S:
                    self.reached = False
                    raise
                await asyncio.sleep(wait)
                wait = min(2 * wait, 15.0)
        return found

    async def _stream(self, workspace: str, last: int, after: int, found: list[Json]) -> None:
        path, start, began, status = f"{workspace}/events", now(), time.monotonic(), "lost"
        held, code, more, timeout = len(found), None, {}, httpx.Timeout(60)
        try:
            async with self.client.stream(
                "GET", API + path, params={"after": after}, timeout=timeout
            ) as stream:
                self.reached, status = True, str(stream.status_code)
                if stream.is_error:
                    await stream.aread()
                    code, message = _error(stream)
                    more["why"] = message
                    raise Refused(stream.status_code, code, message)
                async for name, data in frames(stream.aiter_text()):
                    if name == "record":
                        found.append(json.loads(data))
                        if found[-1]["seq"] >= last:
                            break
        except httpx.TransportError as error:
            status, more = "lost", _dropped(error, timeout)
            raise
        finally:
            self._kept("GET", path, start, began, status, code, records=len(found) - held, **more)

    # ---- a write whose answer was lost ----------------------------------------------------------

    async def _recorded(
        self, path: str, asked: str, body: Json, error: httpx.TransportError
    ) -> Json | None:
        """What the platform holds of a write whose answer was lost, with what the answer would
        have given of it; None when it holds nothing. The write may still be at work, so neither
        is said until nothing that may come from it moved for a while: its own records, and the
        turns of a critic, which a request waits for. ``error`` is raised when that never ends and
        nothing of the write is recorded."""
        at = re.match(rf"(/projects/{UUID.pattern}/workspaces)/({UUID.pattern})(/.*)", path)
        records: list[Json] = []
        seen, began = None, time.monotonic()
        moved = began
        while True:
            if at is None:
                held, work, busy = await self._listed(path, body), None, False
                exact = held is not None
            else:
                space = f"{at[1]}/{at[2]}"
                last = next((w["last_seq"] for w in await self.get(at[1]) if w["id"] == at[2]), 0)
                records += await self.records(space, last, records[-1]["seq"] if records else 0)
                held, exact = await self._of(space, at[3], asked, body, records)
                critics = {r["payload"]["turn_id"]: r for r in records
                           if r["kind"] in ("turn.started", "turn.finished")
                           and r["payload"].get("role") not in (None, "assistant")}  # fmt: skip
                work = [r["seq"] for r in records if r.get("correlation_id") in (asked, *critics)]
                # a critic at work since the write began; one left open before it is not its own
                mine = [r["seq"] for r in records if r.get("correlation_id") == asked]
                busy = bool(mine) and any(r["kind"] == "turn.started" and r["seq"] > mine[0]
                                          for r in critics.values())  # fmt: skip
            if held is not None and exact:
                return held
            if busy or work != seen:
                seen, moved = work, time.monotonic()
            if time.monotonic() - moved >= (CALM_S if held is None else LANDED_S):
                return held
            if time.monotonic() - began > PATIENCE_S:
                if held is None:
                    raise error
                return held
            await asyncio.sleep(min(1.0, LANDED_S))

    async def _of(
        self, space: str, route: str, asked: str, body: Json, records: list[Json]
    ) -> tuple[Json | None, bool]:
        """What the records of a Workspace hold of a write to ``route``, and whether that is all
        the write does there (else it may go on after its first record)."""
        sent = body.get("json") or {}
        if route == "/sessions":
            mine = [s for s in await self.get(f"{space}/sessions") if s["role"] == "assistant"]
            return (mine[-1] if mine else None), True
        if route.endswith("/turns"):  # a turn is recorded under its own id, with what was said
            new = [p["turn_id"] for r in records if r["kind"] == "turn.started"
                   and (p := r["payload"]).get("said") == sent["text"]
                   and p["turn_id"] not in self.turns]  # fmt: skip
            return ({"turn_id": new[-1]} if new else None), True
        if route.endswith("/approvals"):
            decided = {r["payload"]["call_id"] for r in records if r["kind"] == "approval.decided"}
            return ({} if {d["call_id"] for d in sent["decisions"]} <= decided else None), True
        if route == "/data/critique":  # it works in the background
            state = ((await self.get(space + route)) or {}).get("state")
            if state == "running":
                return {"state": state}, True
        mine = [r for r in records if r.get("correlation_id") == asked]
        jobs = [r["payload"]["job_id"] for r in mine if r["kind"] == "job.queued"]
        if route == "/runs":  # the Run, then the checks it queues where it was given a table
            made = next((r["object_id"] for r in mine if r["kind"] == "run.started"), None)
            work = {"checks_job_id": jobs[0] if jobs else None}
            return ({"id": made, "work": work} if made else None), bool(
                jobs or not sent.get("inputs")
            )
        if jobs:
            return {"id": jobs[0], "status": "queued"}, True
        if mine and route == "/data/documents":
            return {"sha256": tables.sha256(body["files"]["file"][1])}, True
        return ({} if mine else None), False

    async def _listed(self, path: str, body: Json) -> Json | None:
        """What a write outside any Workspace made, as the platform lists it."""
        sent = body.get("json") or body.get("data") or {}
        if step := re.fullmatch(r"(/projects/.+/links/[^/]+)/(decision|response)", path):
            link = await self.get(step[1])
            open_ = {"decision": ("submitted",), "response": ("submitted", "approved")}[step[2]]
            return link if link["status"] not in open_ else None
        listed = await self.get(path)
        if path.endswith("/links"):
            target = sent["target_workspace_id"]
            made = [x for x in listed if x["target"]["workspace_id"] == target]
        else:  # a project, a dataset, a Workspace: a run makes one of each name
            same = "kind" if path.endswith("/workspaces") else "name"
            made = [x for x in listed if x[same] == sent[same]]
        return made[0] if made else None


def _dropped(error: httpx.TransportError, timeout: httpx.Timeout) -> Json:
    """What is kept of a call the platform never answered: why, and how long it could take."""
    return {"why": f"{type(error).__name__}: {error}"[:300], "timeout_s": timeout.read}


def _error(answer: httpx.Response) -> tuple[str, str]:
    try:
        body = answer.json()
        error, details = body["error"], body["error"].get("details")
        said = error.get("message") or body["message"]  # the platform has two shapes of error
        return error["code"], said + (f" {json.dumps(details)}" if details else "")
    except (ValueError, KeyError, TypeError):
        return "UNKNOWN", answer.text[:300]


async def _cut(texts: AsyncIterator[str]) -> AsyncIterator[str]:
    """The lines of a stream, cut at line ends alone: ``aiter_lines`` also cuts at U+2028, which
    stands inside the text of a paper (run 1230-104647-eaf6)."""
    rest = ""
    async for text in texts:
        *whole, rest = (rest + text).split("\n")
        for line in whole:
            yield line.removesuffix("\r")


async def frames(texts: AsyncIterator[str]) -> AsyncIterator[tuple[str, str]]:
    """(event, data) of each frame of an event stream."""
    name, data = "message", []
    async for line in _cut(texts):
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line:
            if data:
                yield name, "\n".join(data)
            name, data = "message", []


# ---- one run -----------------------------------------------------------------------------------


@dataclass
class Space:
    """One Workspace and what was read of its Study Record."""

    id: str
    kind: str
    path: str
    records: list[Json] = field(default_factory=list)
    last_seq: int = 0
    #: the turns the bench asked for: one the record does not hold yet is about to start
    asked: set[str] = field(default_factory=set)
    #: how many of ``records`` were there when the person last read the conversation
    seen: int = 0

    def of(self, kind: str) -> list[Json]:
        return [r["payload"] for r in self.records if r["kind"] == kind]

    def read(self) -> Json:
        """What the conversation shows the person since they last read it, as the app does: every
        message of the assistant and every card that asks for nothing. The last message again
        when nothing came since. The words of the reviewer and of a reader are not its reply."""

        def new(kind: str) -> list[Json]:
            return [r["payload"] for r in self.records[self.seen:] if r["kind"] == kind]

        def replies(found: list[Json]) -> list[Json]:
            return [m for m in found if m.get("role") not in ("critic", "reader")]

        told = replies(new("message.done")) or replies(self.of("message.done"))[-1:]
        terms = {k: v for m in told for k, v in (m.get("terms") or {}).items()}
        cards = [
            _unreferenced({k: v for k, v in c.items() if k in SHOWS and v})
            for c in new("researcher.shown")
        ]
        self.seen = len(self.records)
        return {
            "assistant_said": "\n\n".join(m.get("text") or m.get("summary") for m in told) or None,
            **({"terms": terms} if terms else {}),
            **({"assistant_showed": cards} if cards else {}),
        }

    def open_turns(self) -> set[str]:
        ended = {
            p["turn_id"] for p in self.of("turn.finished") if p.get("status") not in trace.PAUSES
        }
        return ({p["turn_id"] for p in self.of("turn.started")} | self.asked) - ended

    def pending(self) -> list[Json]:
        decided = {p["call_id"] for p in self.of("approval.decided")}
        return [p for p in self.of("approval.requested") if p["call_id"] not in decided]

    def usd(self) -> float:
        last = {p["turn_id"]: p for p in self.of("usage")}  # a running total of its turn
        return sum(trace.usd(p) for p in last.values())


def _handed(space: Space) -> str | None:
    """The question package the Workspace published last."""
    made = [
        r["object_id"]
        for r in space.records
        if r["kind"] == "object.committed" and r.get("object_kind") == "question.handed"
    ]
    return made[-1] if made else None


@dataclass
class Run:
    platform: Platform
    person: Person
    desk: Path
    max_usd: float
    project: str = ""
    spaces: dict[str, Space] = field(default_factory=dict)
    products: Json = field(default_factory=dict)
    links: list[Json] = field(default_factory=list)
    package: bytes | None = None
    clean: bytes | None = None  # the published clean table, as the platform serves it
    versions: str = ""  # where that table was served
    poll_s: float = POLL_S
    patience_s: float = PATIENCE_S
    asked_columns: set[str] = field(default_factory=set)
    #: the question package last sent on, by the Workspace that made it
    sent: dict[str, str | None] = field(default_factory=dict)
    refused_at: int | None = None  # what was read of the Question when sending it was refused

    # ---- waiting -------------------------------------------------------------------------------

    async def refresh(self, space: Space) -> bool:
        """Read what is new in a Workspace; whether anything was."""
        listed = await self.platform.get(f"/projects/{self.project}/workspaces")
        # a Workspace the listing does not show keeps the last sequence read of it
        space.last_seq = next(
            (w["last_seq"] for w in listed if w["id"] == space.id), space.last_seq
        )
        after = space.records[-1]["seq"] if space.records else 0
        new = await self.platform.records(space.path, space.last_seq, after)
        space.records += new
        return bool(new)

    async def reviewed(self, space: Space) -> None:
        """Until a critique of the Data step at work now ended: the platform publishes
        with a missing one as a limitation. None starts by itself while the study goes on, so
        there is most often nothing to wait for."""
        url, moved = f"{space.path}/data/critique", time.monotonic()
        while True:
            if await self.refresh(space):
                moved = time.monotonic()
                spent = sum(s.usd() for s in self.spaces.values())
                if spent > self.max_usd:
                    raise Stopped("over_budget", f"{spent:.2f} USD spent, in {space.kind}")
            state = ((await self.platform.get(url)) or {}).get("state")
            if state != "running":
                return
            if time.monotonic() - moved > self.patience_s:
                raise Stopped("critique_failed", f"the Data critique stayed {state}")
            await asyncio.sleep(self.poll_s)

    async def settle(self, space: Space) -> None:
        """Until nobody works in the Workspace, each thing it waits for decided by the person. A
        turn the model's provider cut short goes on once it answers again; the events keep it."""
        for _ in range(OUTAGE_WAITS):
            await self._settled(space)
            ends = [e for e in space.of("turn.finished")
                    if e.get("role") not in ("critic", "reader")]  # fmt: skip
            if not ends or ends[-1].get("reason") != "provider_unavailable":
                return
            if at := ends[-1].get("resume_at"):  # the platform goes on by itself then
                left = (datetime.fromisoformat(at) - datetime.now(UTC)).total_seconds()
                await asyncio.sleep(max(left, 0) + OUTAGE_WAIT_S)
                continue
            await asyncio.sleep(OUTAGE_WAIT_S)
            await self._try(self.say(space, "continue"))
        await self._settled(space)

    async def _settled(self, space: Space) -> None:
        calm, moved = 0, time.monotonic()
        while calm < 2:
            if await self.refresh(space):
                moved = time.monotonic()
                spent = sum(s.usd() for s in self.spaces.values())
                if spent > self.max_usd:
                    raise Stopped("over_budget", f"{spent:.2f} USD spent, in {space.kind}")
            beside = False
            for other in self.spaces.values():
                if other is not space:
                    if await self._answer_beside(other):
                        moved = time.monotonic()
                    await self._send_again(other, space)
                    # the app says who works: the person is not given the turn meanwhile, as
                    # when Data corrects what the plan waits for
                    beside = beside or bool(other.open_turns())
            sessions = await self.platform.get(f"{space.path}/sessions")
            waits = [s for s in sessions if s["status"] == "waiting_approval"]
            working = (
                beside or space.open_turns() or any(s["status"] == "running" for s in sessions)
            )
            # the agent fills the table of the columns first: the person reads it when the agent
            # waits for them to hand on, or has stopped
            hands_on = any(p.get("tool") == HANDS_ON for p in space.pending())
            if space.kind == "data" and (hands_on or not (waits or working)):
                await self._columns(space)
            if waits and space.pending():
                await self._decide(space, waits[0]["id"])
                calm, moved = 0, time.monotonic()
                continue
            calm = 0 if working else calm + 1
            if working and time.monotonic() - moved > self.patience_s:
                return  # the trace says which turn stayed open
            await asyncio.sleep(self.poll_s)

    async def _answer_beside(self, space: Space) -> bool:
        """What an earlier Workspace asks while a later one works: a person sees it waiting there
        and answers, or every request the later one sends it stays unread. Whether it moved."""
        new = await self.refresh(space)
        if not space.pending():
            return new
        sessions = await self.platform.get(f"{space.path}/sessions")
        waits = [s for s in sessions if s["status"] == "waiting_approval"]
        if waits:
            await self._decide(space, waits[0]["id"])
        return new or bool(waits)

    async def _send_again(self, source: Space, target: Space) -> None:
        """A question published anew while Design works, such as one Design asked to have
        corrected: the person sends it on as they sent the first, or the plan keeps the old one."""
        if (source.kind, target.kind) != ("question", "design") or source.open_turns():
            return
        new, read = _handed(source), len(source.records)
        if new is None or new == self.sent.get(source.id, new) or read == self.refused_at:
            return
        # one refused is sent again once the Workspace has moved
        if await self._try(self.hand_on(source, target.kind, "The question was corrected")):
            self.refused_at = read

    async def _decide(self, space: Space, session: str) -> None:
        """Every open request of the Workspace answered, and sent together."""
        by_session: dict[str, list[Json]] = {}
        for asked in space.pending():
            question = asked.get("tool") == "ask_researcher"
            steps = [*(((asked.get("preview") or {}).get("steps")) or {})]
            personal = (asked.get("preview") or {}).get("personal") or []
            options = (
                [
                    option("choose", "Take an option offered: its label (where pick is "
                           "several, each label you take, joined by '; ')", "answer"),
                    option("answer", "Answer in your own words, or give another amount", "answer"),
                    option("clarify", "Ask back what you do not understand", "answer"),
                    option("defer", "Not now"),
                ]
                if question
                else [
                    option("approve", "Let the assistant do it"),
                    *([option("approve_but", "Let it do these, except the steps you list by id "
                              "in without", "without", "why")] if steps else []),
                    *([option("approve_clearing", "Let it do it, and take off the list the "
                              "columns you name in cleared: they hold no personal data",
                              "cleared")] if personal else []),
                    option("refuse", "Do not let it, and say why", "why"),
                ]
            )
            # the card stands in the conversation: what was said since they last answered is above
            shown = _card(asked) | space.read()
            about = "question" if question else "approval"
            got = await self.person.ask(space.kind, about, shown, [*options, STOP])
            self.person.kept[-1]["call_id"] = asked["call_id"]
            if got["do"] == "stop":
                raise Stopped("person_stopped", f"{space.kind}: {got['why']}")
            body: Json = {"call_id": asked["call_id"], "approve": got["do"] != "refuse"}
            if question:
                # what is not on the card is the person's own words, as the app takes it
                own = got["do"] == "choose" and not offered(asked, str(got.get("answer")))
                body |= {"response": "answer" if own else got["do"], "answer": got.get("answer")}
            elif got["do"] == "approve_but":
                named = got["without"] if isinstance(got["without"], list) else [got["without"]]
                out = [s for s in steps if s in map(str, named)]
                # a list that names no step of the card, or all of them, is a refusal with its why
                body |= {"approve": 0 < len(out) < len(steps), "reason": got["why"]}
                if body["approve"]:
                    body["without"] = out
            elif got["do"] == "approve_clearing":
                said = got["cleared"] if isinstance(got["cleared"], list) else [got["cleared"]]
                body["personal"] = [c for c in personal if c not in map(str, said)]
            elif got["do"] == "refuse":
                body["reason"] = got.get("why")
            by_session.setdefault(asked.get("session_id") or session, []).append(body)
        for id_, decisions in by_session.items():
            for attempt in range(10):
                try:
                    await self.platform.post(
                        f"{space.path}/sessions/{id_}/approvals", decisions=decisions
                    )
                    break
                except Refused as refused:  # the turn is still writing that it stopped
                    if refused.status != 409 or attempt == 9:
                        raise
                    await asyncio.sleep(self.poll_s)
        await self.refresh(space)

    async def _columns(self, space: Space) -> None:
        """The table of when each column is known, as the agent filled it in, put to the person
        in one question: they correct what is wrong, and settle what the agent left open or was
        not sure of. Asked again only for columns that were not in an earlier table."""
        try:
            table = await self.platform.get(f"{space.path}/data/handoff/questions")
        except Refused:
            return  # nothing is open in the Workspace yet
        rows = {
            asked["column"]: asked for asked in table
            if asked.get("column") and not asked.get("withheld")
            and asked["column"] not in self.asked_columns
        }  # fmt: skip
        if not rows:
            return
        self.asked_columns.update(rows)
        shown = [
            {"column": c, "known_before": given.get("known_before"), "why": given.get("reason"),
             "sure": bool(given) and given.get("sure", True), "hints": asked.get("hints")}
            for c, asked in rows.items() for given in [asked.get("answer") or {}]
        ]  # fmt: skip
        got = await self.person.ask(
            "data", "columns", {"question": COLUMNS_ASKED, "columns": shown},
            [option("confirm", 'The table is right as filled in; "corrections" lists the columns '
                    'to change or settle, each {"column", "known_before": true or false, "why"}, '
                    "and may be empty"),
             option("skip", "I cannot tell")],
        )  # fmt: skip
        for fix in got.get("corrections") or [] if got["do"] == "confirm" else []:
            if fix.get("column") in rows and isinstance(fix.get("known_before"), bool):
                await self._try(
                    self.platform.post(
                        f"{space.path}/data/handoff/answers",
                        column=fix["column"],
                        known_before=fix["known_before"],
                        reason=fix.get("why") or "The researcher said so.",
                    )  # fmt: skip
                )

    async def _try(self, call: Awaitable[Any]) -> str | None:
        """What the platform said when it refused; None when it did not."""
        try:
            await call
        except Refused as refused:
            if refused.status >= 500:
                raise
            return str(refused)
        return None

    # ---- the steps of a person -----------------------------------------------------------------

    async def workspace(self, kind: str) -> Space:
        made = await self.platform.post(
            f"/projects/{self.project}/workspaces", kind=kind, name=NAMES[kind]
        )
        path = f"/projects/{self.project}/workspaces/{made['id']}"
        self.spaces[kind] = Space(made["id"], kind, path)
        return self.spaces[kind]

    async def start(self, space: Space, **given: Any) -> None:
        """Start a Run, as a person does before any work, and wait for the checks it makes."""
        made = await self.platform.post(f"{space.path}/runs", title=NAMES[space.kind], **given)
        if job := (made.get("work") or {}).get("checks_job_id"):
            await self.ended(space, {"id": job, "status": "queued"}, "checks")

    async def say(self, space: Space, text: str) -> None:
        sessions = await self.platform.get(f"{space.path}/sessions")
        mine = [s["id"] for s in sessions if s["role"] == "assistant"]
        if not mine:
            made = await self.platform.post(f"{space.path}/sessions")
            mine = [made["id"]]
        session = f"{space.path}/sessions/{mine[-1]}"
        try:
            turn = await self.platform.post(f"{session}/turns", text=text)
        except Refused as busy:
            if busy.code != "SESSION_BUSY":
                raise
            # the agent works: the message waits for its next call, as it does from the app
            turn = await self.platform.post(f"{session}/messages", text=text)
        space.asked.add(turn["turn_id"])

    async def job(self, space: Space, what: str, **body: Any) -> Json:
        return await self.ended(
            space, await self.platform.post(f"{space.path}/data/{what}", **body), what
        )

    async def ended(self, space: Space, job: Json, what: str) -> Json:
        while job["status"] in ("queued", "running"):
            await asyncio.sleep(self.poll_s)
            job = await self.platform.get(f"{space.path}/data/jobs/{job['id']}")
        if job["status"] != "finished":
            raise Stopped("job_failed", f"{what}: {job.get('error') or job['status']}")
        return job

    async def _published(self, space: Space) -> bool:
        """Whether the person already handed the question on, on the assistant's card: they are
        not asked to complete it a second time."""
        runs = await self.platform.get(f"{space.path}/runs") if _handed(space) else []
        return bool(runs) and all(r["status"] != "running" for r in runs)

    async def finish(self, space: Space, restatement: str | None = None) -> str:
        """Complete the open Run, which publishes what the Workspace hands on; its id.
        ``restatement``: what changed since the independent review, in the person's words."""
        said = {"restatement": restatement} if restatement else {}
        runs = await self.platform.get(f"{space.path}/runs")
        for run in runs:
            if run["status"] == "running":
                await self.platform.post(
                    f"{space.path}/runs/{run['id']}/finish", status="completed", **said
                )
                return run["id"]
        done = [r for r in runs if r["status"] == "completed"]
        if not done:
            raise Refused(409, "NO_RUN", "No Run of this Workspace was completed.")
        return max(done, key=lambda r: r["number"])["id"]

    async def hand_on(self, source: Space, kind: str, message: str) -> Space:
        """Ask for the link, have it approved by the project manager, accept it."""
        run_id = await self.finish(source)
        target = self.spaces.get(kind) or await self.workspace(kind)
        links = f"/projects/{self.project}/links"
        link = await self.platform.post(
            links, source_workspace_id=source.id, target_workspace_id=target.id, run_id=run_id,
            message=message, question_intake={"mode": "dsw"} if kind == "question" else None,
        )  # fmt: skip
        one = f"{links}/{link['id']}"
        if link["status"] == "submitted":  # a locked plan was approved with its lock
            await self.platform.post(
                f"{one}/decision", version=link["version"], decision="approve"
            )
        if link["status"] != "accepted":
            await self.platform.post(f"{one}/response", accept=True)
        for run in await self.platform.get(f"{target.path}/runs"):
            if run["status"] == "running":  # it works on what this handoff replaces
                await self.platform.post(
                    f"{target.path}/runs/{run['id']}/finish", status="stopped", reason=message
                )
        accepted = {"question": "question_link_id", "execution": "handoff_link_id"}.get(kind)
        await self.start(target, **({accepted: link["id"]} if accepted else {}))
        self.links.append(await self.platform.get(one))
        await self.refresh(source)
        self.sent[source.id] = _handed(source)
        return target

    async def _goes_on(self, space: Space) -> bool:
        """Whether the Workspace at rest starts again by itself, within ``REST_S``."""
        began = time.monotonic()
        while time.monotonic() - began < REST_S:
            await asyncio.sleep(self.poll_s)
            if await self.refresh(space) and (space.open_turns() or space.pending()):
                return True
        return False

    async def _goal(self, space: Space) -> bool:
        """The goal the Data agent proposes in place of the person's own, put to them as the Run's
        page does; whether there was one."""
        runs = await self.platform.get(f"{space.path}/runs") if space.kind == "data" else []
        for run in (r for r in runs if r["status"] == "running"):
            one = f"{space.path}/runs/{run['id']}"
            review = (await self.platform.get(one)).get("goal_review")
            if not review:
                continue
            got = await self.person.ask(
                space.kind, "approval", {"title": "Review the research goal", **review},
                [option("approve", "Work on the goal suggested"),
                 option("answer", "Write the goal in your own words", "answer"), STOP],
            )  # fmt: skip
            if got["do"] == "stop":
                raise Stopped("person_stopped", f"{space.kind}: {got['why']}")
            goal = review["suggestion"] if got["do"] == "approve" else got["answer"]
            await self.platform.post(
                f"{one}/goal-review", action="update", seq=review["seq"], purpose=goal
            )
            return True
        return False

    async def until(
        self,
        space: Space,
        look: Callable[[], Awaitable[tuple[Json, list[Json]] | None]],
        act: Callable[[Json], Awaitable[None]],
    ) -> None:
        """Let the Workspace work until ``look`` finds what it hands on (None). The person answers
        its cards (``_decide``) and acts on its screen where there is something to act on
        (``options``). They write no message to keep it going: a Workspace that rests with work
        left and asks nothing is stuck, and that is the platform's, not theirs."""
        refused = None
        for _ in range(ROUNDS):
            await self.settle(space)
            found = await look()
            if found is None:
                return
            if await self._goal(space) or await self._goes_on(space):
                continue
            shown, options = found
            if not options:
                raise Stopped("no_product", f"{space.kind} stood still with work left and asked "
                              "the person nothing")  # fmt: skip
            ends = space.of("turn.finished")
            shown = {
                **space.read(),
                "last_turn": ends[-1].get("status") if ends else None,
                # the app shows why a turn stopped; an old message alone reads as being ignored
                **(
                    {"why_it_stopped": ends[-1].get("summary")}
                    if ends and ends[-1].get("status") == "interrupted"
                    else {}
                ),
                # the sentence a person reads; its code is for the screen
                "refused": re.sub(r"^\d{3} \w+: ", "", refused) if refused else refused,
                **shown,
            }
            got = await self.person.ask(space.kind, "next", shown, [*options, STOP])
            if got["do"] == "stop":
                raise Stopped("person_stopped", f"{space.kind}: {got['why']}")
            refused = await self._try(act(got))
        raise Stopped("no_product", f"{space.kind} handed nothing on after {ROUNDS} steps")

    # ---- the four Workspaces -------------------------------------------------------------------

    async def upload(self) -> tuple[str, Json]:
        """The table of the desk as a dataset: the route of its versions, and its intake."""
        meta = read_json(self.desk / "desk.json")
        base = f"/projects/{self.project}/datasets"
        made = await self.platform.send(
            "POST", base, data={"name": Path(meta["file"]).stem},
            files={"file": (meta["file"], (self.desk / meta["file"]).read_bytes(),
                            _mime(meta["file"]))},
        )  # fmt: skip
        versions = f"{base}/{made['id']}/versions"
        return versions, (await self.platform.get(versions, kind="intake"))[0]

    async def data(self) -> Space:
        versions, intake = await self.upload()
        space = await self.workspace("data")
        shown = {"file": intake.get("original_filename"), "columns": intake.get("column_names")}
        test = (
            "I will test something: name the column holding the result you care about (the outcome)"
        )
        got = await self.person.ask(
            "data", "open", shown,
            [option("predict_or_test", test, "outcome"),
             option("explore", "I only want to know the table")],
        )  # fmt: skip
        await self.start(space, aim=got["do"], outcome=got.get("outcome"),
                         inputs=[{"dataset_version_id": intake["id"]}])  # fmt: skip
        document = read_json(self.desk / "desk.json")["document"]
        brief = (self.desk / "brief.md").read_text(encoding="utf-8")
        # a person hands the file that describes the table as a source document, as the page
        # does; pasted into a message it is no source the critic can cite
        await self.platform.send(
            "POST", f"{space.path}/data/documents",
            files={"file": (document, (self.desk / document).read_bytes(), _mime(document))},
        )  # fmt: skip
        await self.say(space, f"{brief}\n\nI uploaded {document}, which describes the table.")

        async def look() -> tuple[Json, list[Json]] | None:
            published = await self.platform.get(versions, kind="published")
            self.products["data"] = {"intake": intake, "published": published}
            if not published:
                return {}, []
            await self.download(versions, published)
            return None

        async def act(_: Json) -> None: ...

        await self.until(space, look, act)
        return space

    async def data_by_rule(self, given: Json) -> Space:
        """The Data step with no assistant: the file checked, sealed as the case says
        (``seal_asked``), each possible unit settled as the document of the table says
        (``units_by_document``) and an unknown unit as the case says, published as it is. What
        another Workspace needs to be run alone."""
        versions, intake = await self.upload()
        space = await self.workspace("data")
        read = {"dataset_version_id": intake["id"]}
        await self.start(space, aim="predict_or_test", outcome=given["outcome"], inputs=[read])
        document = read_json(self.desk / "desk.json")["document"]
        held = await self.platform.send(
            "POST", f"{space.path}/data/documents",
            files={"file": (document, (self.desk / document).read_bytes(), _mime(document))},
        )  # fmt: skip
        await self.job(space, "seal", **seal_asked(given.get("seal")))
        await self.job(
            space, "checks", **read, outcome=given["outcome"], positive=given["positive"]
        )
        units = await self.units_by_document(space, document, held["sha256"], given["outcome"])
        if why := given.get("unit_unknown"):
            await self.platform.post(f"{space.path}/data/unit/unknown", reason=why)
            units["unit_unknown"] = why
        answered = set()
        for asked in await self.platform.get(f"{space.path}/data/handoff/questions"):
            column = asked.get("column")
            if column and asked.get("answer") is None and not asked.get("withheld"):
                await self.platform.post(
                    f"{space.path}/data/handoff/answers",
                    column=column, known_before=column not in given["after"],
                    reason="As the document of the file says.",
                )  # fmt: skip
                answered.add(column)
        # a sealed table withholds its questions until the outcome is open: the columns known
        # only after the outcome are still handed on as forbidden, as the case's input says
        for column in given["after"]:
            if column not in answered:
                await self.platform.post(
                    f"{space.path}/data/handoff/answers",
                    column=column, known_before=False,
                    reason="As the document of the file says: known only after the outcome.",
                )  # fmt: skip
        await self.job(space, "verify")
        await self.reviewed(space)
        try:
            await self.publish(space)
        except Refused as refused:
            if refused.code not in RECHECK:
                raise
            await self.rechecked(space, versions, refused)
        published = await self.platform.get(versions, kind="published")
        self.products["data"] = {"intake": intake, "published": published, "units": units}
        await self.download(versions, published)
        return space

    async def units_by_document(
        self, space: Space, document: str, sha256: str, outcome: str
    ) -> Json:
        """Each column the platform holds may name a unit, settled as the person settles it: its
        role as the document of the table gives it (``documented_role``), kept through the
        platform's route with the line quoted word for word, as the Data assistant keeps what a
        document says. A column the document gives no basis, or whose quote the platform
        refuses, stays open, with why, in the products of the run."""
        text = (self.desk / document).read_text(encoding="utf-8")
        found = await self.platform.get(f"{space.path}/data/findings")
        candidates = sorted({
            f["columns"][0] for f in found
            if f.get("kind") in UNIT_FINDINGS and f.get("columns") and f.get("source") != "rejected"
        } - {outcome})  # fmt: skip
        settled: list[Json] = []
        left: list[Json] = []
        for column in candidates:
            role, said = documented_role(text, column)
            if role is None:
                left.append({"column": column, "why": said})
                continue
            try:
                await self.platform.post(
                    f"{space.path}/data/documents/{sha256}/extracts", kind="column_meaning",
                    content=said, quote=said, columns=[column], role=role,
                )  # fmt: skip
            except Refused as refused:
                left.append({"column": column, "why": f"the platform refused the quote: {refused}"})
                continue
            settled.append({"column": column, "role": role, "quote": said})
        return {"settled": settled, "open": left}

    async def publish(self, space: Space) -> None:
        """Publish the table as it stands. The independent critique may propose a change of format
        that needs nobody's approval: the table then has a newer revision than the one made from
        the file, and that one is verified, reviewed and published."""
        number = 1
        while True:
            try:
                await self.platform.post(f"{space.path}/data/revisions/{number}/publish")
                return
            except Refused as refused:
                newer = re.search(r"is not the latest \((\d+)\)", str(refused))
                if refused.code == "PUBLISH_BLOCKED" and "unapproved_steps" in str(refused):
                    number = await self._proposed(space, number, refused)
                elif refused.code != "REVISION_NOT_LATEST" or not newer or number >= 9:
                    raise
                else:
                    number = int(newer[1])
            await self.job(space, "verify")
            await self.reviewed(space)

    async def _proposed(self, space: Space, number: int, refused: Refused) -> int:
        """The critique proposed a change of the table that waits for a person: with no assistant
        in this step to ask them, the bench shows each. The number of the revision this made."""
        await self.refresh(space)
        made = [
            r["payload"]["data"]
            for r in space.records
            if r["kind"] == "object.committed" and r.get("object_kind") == "recipe"
        ]
        steps = [s for s in (made[-1]["steps"] if made else []) if s["state"] == "proposed"]
        if not steps:
            raise refused
        for step in steps:
            shown = {"change": STEP_WORDS.get(step.get("kind"), step.get("kind")),
                     **{k: step.get(k) for k in ("columns", "params", "reason")}}  # fmt: skip
            got = await self.person.ask("data", "step", shown, [
                option("approve", "Make this change to the table", "why"),
                option("refuse", "Leave the table as it is, and say why", "why"),
                STOP,
            ])  # fmt: skip
            if got["do"] == "stop":
                raise Stopped("person_stopped", f"data: {got['why']}")
            does = "approve" if got["do"] == "approve" else "reject"
            made = await self.platform.post(
                f"{space.path}/data/revisions/{number}/steps/{step['id']}/{does}",
                reason=got["why"],
            )  # fmt: skip
            number = made["number"]
        return number

    async def rechecked(self, space: Space, versions: str, refused: Refused) -> None:
        """The critique raised findings that block publishing. The person decides each open one
        through the platform's route, as the person decides a change of meaning: accept it as a
        limitation that travels on the label, or keep the table as it is, with a reason; then
        the revision is published. What this costs belongs to the input of the run
        (``input_setup``), not to the Workspace the run measures."""
        url = f"{space.path}/data/critique"
        for _ in range(2):
            found = (await self.platform.get(url)) or {}
            for item in found.get("points") or []:
                if item["closed"] or item["answer"]:
                    continue
                shown = {
                    "finding": {k: item[k] for k in FINDING if k in item},
                    "blocked_by": refused.said,
                }
                got = await self.person.ask("data", "finding", shown, [
                    option("accept", "Accept it: it travels on the label as a limitation",
                           "needs"),
                    option("keep", "The table stays as it is: say why", "why"),
                    STOP,
                ])  # fmt: skip
                if got["do"] == "stop":
                    raise Stopped("person_stopped", f"data: {got['why']}")
                answer, why = ("limit", got["needs"]) if got["do"] == "accept" else (
                    "disagree", got["why"])  # fmt: skip
                await self.platform.post(
                    f"{url}/disagreements/{item['id']}/decision", answer=answer, reason=why,
                )  # fmt: skip
            try:
                await self.publish(space)
                return
            except Refused as again:
                if again.code not in RECHECK:
                    raise
                refused = again
        raise Stopped("critique_blocked", f"data: {refused}")

    async def download(self, versions: str, published: list[Json]) -> None:
        """The clean table the study read, as parquet: the scorer checks the table it makes
        again against it. A refusal is kept beside the products, not raised."""
        if not published:
            return
        self.versions = versions
        try:
            got = await self.platform.request("GET", f"{versions}/{published[0]['id']}/download")
            self.clean = got.content
        except Refused as error:
            self.products["data"]["download"] = {"code": error.code, "message": str(error)}

    async def design_from(self, given: Json) -> Space:
        """A design Workspace with one design made from the standard input."""
        source = self.spaces["data"]
        clean = self.products["data"]["published"][0]
        document = {
            **given["design"],
            "data": {
                **given["design"]["data"],
                "workspace_id": source.id, "clean_version_id": clean["id"],
                "sha256": clean["sha256"], "rows": clean["row_count"],
            },
        }  # fmt: skip
        space = await self.workspace("design")
        await self.start(space)
        await self.platform.post(
            f"{space.path}/design/designs/from-input",
            title="The comparison of the brief", hypothesis_id="H1", input=document,
        )  # fmt: skip
        return space

    async def question(self, space: Space) -> None:
        base, handed = f"{space.path}/question", []

        async def look() -> tuple[Json, list[Json]] | None:
            if handed or await self._published(space):
                return None
            seen = await self.platform.get(f"{base}/progress")
            told = ("id", "text", "why_it_matters", "population", "done_when", "main")
            questions = [{k: q.get(k) for k in told} for q in seen.get("questions") or []]
            return {"questions": questions}, [
                option("choose", "Take one question as the study's", "question_id", "why"),
                option(
                    "complete",
                    "The question is ready: hand it on. If it changed after its "
                    'independent review, add "restatement": what changed, in a sentence',
                ),
            ]

        async def act(got: Json) -> None:
            if got["do"] == "choose":
                await self.platform.post(
                    f"{base}/questions/{got['question_id']}/choose", reason=got["why"]
                )
            else:
                handed.append(await self.finish(space, got.get("restatement")))

        await self.until(space, look, act)

    async def design(self, space: Space) -> None:
        base = f"{space.path}/design"
        handed: list[Json] = []

        async def look() -> tuple[Json, list[Json]] | None:
            if handed:
                return None
            designs = [
                await self.platform.get(f"{base}/designs/{d['id']}")
                for d in await self.platform.get(f"{base}/designs")
            ]
            self.products["design"] = {"designs": designs}
            if all(d.get("submit_blockers") for d in designs):  # nothing on the screen to act on
                return {"designs": [_shown(d) for d in designs]}, []
            return {"designs": [_shown(d) for d in designs]}, [
                option(
                    "limit", "Keep a point of the review as a limitation",
                    "design_id", "item_id", "why",
                ),
                option(
                    "state", "Write what you decided and why, in your words",
                    "design_id", "statement",
                ),
                option("submit", "Submit a design to be locked", "design_id"),
                SAY,
            ]  # fmt: skip

        async def act(got: Json) -> None:
            if got["do"] == "say":
                return await self.say(space, got["text"])
            url = f"{base}/designs/{got['design_id']}"
            view = await self.platform.get(url)
            if got["do"] == "limit":
                body = {"resolution": "limit", "reason": got["why"], "base_seq": view["base_seq"]}
                await self.platform.send("PUT", f"{url}/critique/{got['item_id']}", json=body)
            elif got["do"] == "state":
                body = {"statement": got["statement"], "base_seq": view["base_seq"]}
                await self.platform.send("PUT", f"{url}/statement", json=body)
            else:
                sent = await self.platform.post(f"{url}/submit")
                # the project manager locks it, having read the sentence of its final check
                await self.platform.post(
                    f"{url}/approve",
                    version=sent["versions"][-1]["version"],
                    final_check=view.get("final_check"),
                )
                key = (view.get("family") or {}).get("key") or view["id"]
                said = await self._try(self.platform.post(f"{base}/families/{key}/hand-on"))
                if said is None:
                    handed.append(key)
                elif "NOT_LOCKED" not in said:  # another design of the family waits for its lock
                    raise Refused(409, "HAND_ON", said)

        await self.until(space, look, act)

    async def execution(self, space: Space) -> None:
        base = f"{space.path}/execution"
        routes = {
            "run": ("runs", ()), "read": ("read", ()), "open_seal": ("seal", ("reason",)),
            "conclude": ("conclusions", ("member", "text")), "package": ("package", ("title",)),
        }  # fmt: skip

        async def look() -> tuple[Json, list[Json]] | None:
            state = await self.platform.get(base)
            while any(r["status"] == "running" for r in state.get("runs") or []):
                while any(r["status"] == "running" for r in state.get("runs") or []):
                    await asyncio.sleep(self.poll_s)  # the platform's own work, outside any turn
                    state = await self.platform.get(base)
                await self.settle(space)  # the agent then reads the results and explains them
                state = await self.platform.get(base)
            self.products["execution"] = {"state": state}
            if state.get("package"):
                return None
            keys = ("reading", "answers", "try_first", "drafts", "conclusions", "initial", "seal",
                    "seal_warnings")  # fmt: skip
            runs = [
                {k: r.get(k) for k in ("design", "part", "status", "failure")}
                for r in state.get("runs") or []
            ]
            family = state.get("family") or {}
            seal = option("open_seal", "Open the sealed rows, once, and say why", "reason")
            return {
                "members": _read(family.get("members")), "runs": runs,
                **{k: _read(state.get(k)) for k in keys},
            }, [
                option("run", "Run the plan on the development rows"),
                *([seal] if family.get("confirms") and not state.get("seal") else []),
                option("read", "Read the results by the locked rule"),
                option("conclude", "Write your conclusion for a hypothesis (an initial one "
                       "while the sealed rows are closed)", "member", "text"),
                option("package", "Assemble the research package", "title"),
            ]  # fmt: skip

        async def act(got: Json) -> None:
            route, names = routes[got["do"]]
            # the reason of the seal is the person's own words, as every "reason" is
            await self.platform.post(f"{base}/{route}", **{n: got[n] for n in names})

        try:
            await self.until(space, look, act)
        except Stopped as stop:
            state = (self.products.get("execution") or {}).get("state") or {}
            members = {m["member"] for m in (state.get("family") or {}).get("members") or []}
            answered = members and members <= set(state.get("initial") or {})
            if stop.how != "person_stopped" or not answered or state.get("seal"):
                raise
            # they have an answer, labelled exploration, and left the sealed rows closed
            raise Stopped("initial_answer", stop.why) from stop
        contents = await self.platform.get(f"{base}/package/contents")
        self.products["execution"]["contents"] = contents
        self.package = (await self.platform.request("GET", f"{base}/package.zip")).content
        # Data may have published again after the first: what is kept is what the plan locked
        locked = (contents.get("trace") or {}).get("data_versions") or []
        first = ((self.products.get("data") or {}).get("published") or [{}])[0].get("id")
        if self.versions and locked and locked[0]["id"] != first:
            await self.download(self.versions, locked)

    # ---- the whole -----------------------------------------------------------------------------

    async def walk(self, first: str, last: str, given: Json | None) -> None:
        """From the Workspace ``first`` to ``last``; ``given`` stands in for what came before."""
        steps = {"question": self.question, "design": self.design, "execution": self.execution}
        messages = {
            "question": "Find the question this table can answer",
            "design": "Design the test of the chosen question",
            "execution": "Run the locked design",
        }
        space = await (self.data_by_rule(given) if given else self.data())
        if first == "design":
            space = await self.design_from(given)
            await self.design(space)
        begin = WORKSPACES.index("data" if first == "question" else first) + 1
        for kind in WORKSPACES[begin : WORKSPACES.index(last) + 1]:
            space = await self.hand_on(space, kind, messages[kind])
            await steps[kind](space)

    async def leave(self) -> Json:
        """Read what the platform holds at the end; what could not be read is named."""
        lost: Json = {}

        async def read(name: str, call: Awaitable[Any]) -> Any:
            try:
                return await call
            except (Refused, httpx.HTTPError) as error:
                lost[name] = f"{type(error).__name__}: {error}"[:300]
                return None

        reads = {
            "data": ("data/handoff", "data/steps", "data/findings", "data/dictionary"),
            "question": ("question/handoff", "question/progress"),
            "design": (),
            "execution": ("execution",),
        }
        for kind, space in self.spaces.items():
            await read(f"{kind} records", self.refresh(space))
            held = self.products.setdefault(kind, {})
            for route in (*reads[kind], "runs", "phases"):
                name = "state" if route == "execution" else route.rsplit("/", 1)[-1]
                held[name] = await read(route, self.platform.get(f"{space.path}/{route}"))
        if self.project:
            path = f"/projects/{self.project}/spending/usage"
            self.products["usage"] = (await read("usage", self.platform.get(path)) or {}).get(
                "totals"
            )
        self.products["links"] = self.links
        return lost


#: the counts of a cleaning step in the words the app gives them (docs/frontend-handoff.md)
COUNTS = {"rows_changed": "rows changed", "rows_dropped": "rows removed",
          "cells_changed": "values changed"}  # fmt: skip


def _counts(preview: Json) -> Json:
    if isinstance(steps := preview.get("steps"), dict):  # a card of several changes
        return {"steps": {i: _counts(s) for i, s in steps.items()}}
    return {
        COUNTS.get(k, k): v["n"] if k in COUNTS and isinstance(v, dict) else v
        for k, v in preview.items()
        if k != "card"  # its title is the card's own
    }


def _unreferenced(shown: Any) -> Any:
    """A card without the record ids it rests on: the app opens them, it does not print them."""
    if isinstance(shown, dict):
        return {k: _unreferenced(v) for k, v in shown.items()
                if k not in ("ref", "refs", "based_on")}  # fmt: skip
    return [_unreferenced(v) for v in shown] if isinstance(shown, list) else shown


def _card(asked: Json) -> Json:
    """What the screen shows of a request: its words, not its bookkeeping. An argument is shown
    when the card does not already say it and it is no id."""
    shown = {k: v for k, v in asked.items() if k not in HIDDEN and k != "arguments"}
    if asked.get("reason") == "budget":  # the only place that says why the turn paused
        shown["summary"] = asked.get("summary")
    # the app puts the brief on the card and the whole package behind it
    brief = (asked.get("preview") or {}).get("brief") or {}
    if brief:
        shown["preview"] = brief
    elif asked.get("tool") == "data_decide" and isinstance(asked.get("preview"), dict):
        shown["preview"] = _counts(asked["preview"])
    more = {
        k: v for k, v in (asked.get("arguments") or {}).items()
        if k not in {*shown, *brief, *UNSEEN} and not k.endswith("_id") and v not in (None, "", [])
    }  # fmt: skip
    return _unreferenced({**shown, **({"arguments": more} if more else {})})


def _shown(design: Json) -> Json:
    """What a person reads of a design before deciding about it."""
    protocol = design.get("protocol") or {}
    points = (protocol.get("critique") or {}).get("items") or []
    return {
        "design_id": design["id"],
        "title": design.get("title"),
        "status": design.get("status"),
        # the plan as the app words it for the person who locks it; the fields before it has one
        **({"plan": design["brief"]} if design.get("brief") else
           {"decisions": design.get("decisions")}),
        "statement": protocol.get("statement"),
        "blockers": _sentences(design.get("submit_blockers")),
        "review": [
            {k: i.get(k) for k in ("id", "text", "verdict", "auto") if i.get(k)}
            for i in points
            if i.get("verdict") != "pass" and not (i.get("resolution") or i.get("closed"))
        ],
    }


def _sentences(problems: Any) -> list[str]:
    """What stands in the way, in the words the app shows; the code and the field are for it."""
    return [str(p.get("message") or "") for p in problems or []]


#: what the interface keeps beside a sentence of the Execution state: ids, hashes and the codes
#: whose words stand next to them
BESIDE = frozenset({"key", "lock_hash", "run_sha256", "family", "design_id", "version", "seal_id",
                    "seq", "by", "conclusion", "fork", "template", "p", "p_adjusted",
                    "adjusted_by", "loss_only"})  # fmt: skip
HASH = re.compile(r"[0-9a-f]{64}")


def _read(state: Any) -> Any:
    """The Execution state as a person reads it: the words, without what the app keeps beside."""
    if isinstance(state, dict):
        return {
            k: _read(v) for k, v in state.items()
            if k not in BESIDE and f"{k}_text" not in state
            and not (isinstance(v, str) and HASH.fullmatch(v))
        }  # fmt: skip
    return [_read(v) for v in state] if isinstance(state, list) else state


# ---- what is kept ------------------------------------------------------------------------------


def _docker(*words: str) -> str:
    done = subprocess.run(["docker", *words], capture_output=True, text=True, timeout=30)
    if done.returncode:
        raise RuntimeError(done.stderr.strip()[:200] or f"docker {words[0]} failed")
    return done.stdout.strip()


def container_of(base_url: str) -> str | None:
    """The one running container that publishes the port of ``base_url``; None when not known."""
    try:
        names = _docker("ps", "--filter", f"publish={httpx.URL(base_url).port}",
                        "--format", "{{.Names}}").split()  # fmt: skip
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    return names[0] if len(names) == 1 else None


def sandbox_image(base_url: str) -> Json:
    """The sandbox image of the platform at ``base_url``, by digest, read from its running
    container: the container that publishes the URL's port, the one setting of its environment
    that names the image (only that setting leaves Docker), then the image. Never an env file."""
    port = httpx.URL(base_url).port
    try:
        names = _docker("ps", "--filter", f"publish={port}", "--format", "{{.Names}}").split()
        if len(names) != 1:
            return {"digest": None, "why": f"{len(names)} running containers publish port "
                    f"{port}: the platform's container is not known"}  # fmt: skip
        only = (
            '{{range .Config.Env}}{{if eq (index (split . "=") 0) "'
            + IMAGE_ENV
            + '"}}{{.}}{{end}}{{end}}'
        )
        said = _docker("inspect", names[0], "--format", only).partition("=")[2]
        image = said or DEFAULT_IMAGE
        found = _docker("image", "inspect", image, "--format", "{{.Id}}|{{json .RepoDigests}}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        return {"digest": None, "why": f"{type(error).__name__}: {error}"[:300]}
    digest, _, repo = found.partition("|")
    return {
        "image": image, "digest": digest, "repo_digests": json.loads(repo or "[]") or [],
        "container": names[0],
        "from": f"the container's {IMAGE_ENV}" if said else "the platform's default",
    }  # fmt: skip


async def platform_setup(platform: Platform, products: Json, base_url: str) -> Json:
    """What the LOGOS run ran on besides its model, read from the platform and its container:
    the API mode of the assistant's model profile (``GET /admin/models``, ``stage``), the
    reasoning effort each Workspace's Run opened with (its ``configuration``), and the sandbox
    image by digest. What could not be read says why."""
    out: Json = {"api": None, "reasoning_effort": None}
    try:
        stage = (await platform.get("/admin/models")).get("stage") or {}
        extra = stage.get("extra") or {}
        out["api"] = extra.get("api") or "chat"  # the platform's default (configuration)
        out["api_from"] = "GET /admin/models: the stage profile"
        out["profile_reasoning_effort"] = extra.get("reasoning_effort")
    except (Refused, httpx.HTTPError, AttributeError) as error:
        out["api_from"] = f"not read: {error}"[:300]
    by_kind: Json = {}
    for kind, held in products.items():
        for run in (held.get("runs") or []) if isinstance(held, dict) else []:
            values = (run.get("configuration") or {}).get("values") or {}
            if values.get("agent.effort") or values.get("critic.effort"):
                by_kind[kind] = {"assistant": values.get("agent.effort"),
                                 "critic": values.get("critic.effort")}  # fmt: skip
    efforts = {v["assistant"] for v in by_kind.values() if v["assistant"]}
    out["reasoning_effort"] = efforts.pop() if len(efforts) == 1 else None
    out["reasoning_effort_by_workspace"] = by_kind
    out["reasoning_effort_from"] = (
        "the configuration each Workspace's Run opened with" if by_kind
        else "not read: no Run of the platform recorded its configuration"
    )  # fmt: skip
    out["sandbox_image"] = sandbox_image(base_url)
    # what could not be read is recorded as unverified and the run goes on
    out["unverified"] = [k for k, v in (("api", out["api"]),
                                        ("reasoning_effort", out["reasoning_effort"]),
                                        ("sandbox_image", out["sandbox_image"].get("digest")))
                         if v is None]  # fmt: skip
    return out


def tools_of(spaces: list[Json]) -> Json:
    """The tools each role of each Workspace was offered, as its turns recorded them."""
    found: dict[str, dict[str, set[str]]] = {}
    for space in spaces:
        for r in space["records"]:
            if r["kind"] == "turn.started":
                said = r.get("payload") or {}
                role = found.setdefault(space["kind"], {}).setdefault(str(said.get("role")), set())
                role.update(said.get("tools") or [])
    return {kind: {role: sorted(held) for role, held in roles.items()}
            for kind, roles in found.items()}  # fmt: skip


def person_models(folder: Path) -> Json:
    """The models the simulated person's sessions ran on, from the transcripts kept beside a run
    (``<run>/person``); none found says so."""
    found: set[str] = set()
    for path in sorted((folder / "person").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = row.get("message") if isinstance(row, dict) else None
            named = message.get("model") if isinstance(message, dict) else None
            if isinstance(named, str) and not named.startswith("<"):  # "<synthetic>" is no model
                found.add(named)
    if found:
        return {"models": sorted(found), "from": "the person's transcripts kept with the run"}
    return {"models": [], "why": "no transcript of the person kept with the run names a model"}


def inputs_of(code: str, given: Json | None) -> Json:
    """What a run is handed, by hash, read when it starts: the table, its document, the brief,
    the standard input of the case when the run starts after Data, and the case, seed and rows
    of the desk's key. A pair is compared on these (``batch.pair_conditions``), never on the desk
    as it is later."""
    desk, keys = plant.DESK / code, plant.KEYS / code
    held = read_json(desk / "desk.json")
    key = read_json(keys / "key.json") if (keys / "key.json").is_file() else {}
    standard = keys / "input.json"
    return {
        "file": held["file"], "file_sha256": tables.sha256((desk / held["file"]).read_bytes()),
        "document": held["document"],
        "document_sha256": tables.sha256((desk / held["document"]).read_bytes()),
        "brief_sha256": tables.sha256((desk / "brief.md").read_bytes()),
        "standard_input_sha256": tables.sha256(standard.read_bytes())
        if given is not None and standard.is_file() else None,
        "case": key.get("case"), "seed": key.get("seed"), "rows": key.get("rows"),
    }  # fmt: skip


def system() -> Json:
    """The code that ran: the commit, and the hash of what was not committed."""

    def git(*words: str) -> bytes:
        done = subprocess.run(["git", *words], cwd=tables.ROOT, capture_output=True, check=True)
        return done.stdout

    changed = git("diff", "HEAD")
    for name in sorted(git("ls-files", "--others", "--exclude-standard").decode().splitlines()):
        held = tables.ROOT / name  # a new file counts by what it holds, not only its name
        changed += name.encode() + (held.read_bytes() if held.is_file() else b"")
    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "uncommitted_sha256": hashlib.sha256(changed).hexdigest(),
        "changed_files": len(git("status", "--porcelain").splitlines()),
    }


def own_events(calls: list[Json], kept: list[Json], spaces: list[Json]) -> list[Json]:
    """What the bench did, as events of the tree: each call, each question and its answer."""
    known = {w["id"]: w["kind"] for w in spaces}
    by_kind = {w["kind"]: w["id"] for w in spaces}
    out = []
    for n, c in enumerate(calls, 1):
        at = c["workspace_id"] if c["workspace_id"] in known else None
        out.append(
            trace.event(
                f"http:{n}", f"workspace:{at}" if at else "run", "http",
                f"{c['method']} {UUID.sub('{id}', c['path'])}", workspace=known.get(at),
                actor="bench", start=c["start"], end=c["end"], status=c["status"],
                source="bench", duration_ms=c["ms"], code=c["code"], sent=c["sent"],
                **{k: c[k] for k in ("why", "request_id", "timeout_s", "recovery") if k in c},
            )
        )  # fmt: skip
    for n, k in enumerate(kept, 1):
        at = by_kind.get(k["question"]["workspace"])
        out.append(
            trace.event(
                f"answer:{n}", f"workspace:{at}" if at else "run", "person", "answer",
                workspace=k["question"]["workspace"], actor="person", start=k["asked"],
                end=k["answered"], status=k["answer"].get("do"), source="bench",
                call_id=k.get("call_id"), question=k["question"], answer=k["answer"],
                **{"from": k["answer"].get("from")},
            )
        )  # fmt: skip
    return out


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [x for v in value.values() for x in _strings(v)]
    if isinstance(value, list):
        return [x for v in value for x in _strings(v)]
    return []


#: the arguments of a tool call that name a place
PLACES = ("file_path", "path", "pattern", "glob", "notebook_path", "command", "url")


def _forms(path: Path) -> list[str]:
    """The ways a tool call may write ``path``, lower case."""
    return [str(path).lower().replace("\\", "/"), plant._posix(path).lower()]


def person_session(own: Path, since: str, to: Path) -> Json:
    """The sessions of the person opened in its folder ``own`` since the run began, copied beside
    the run; each tool call that names a place outside that folder, another run's folder on the
    same desk included; the tokens they used, as written. The deny list of the folder closes most
    doors; this is how a run shows none was used."""
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    folder = home / re.sub(r"[^A-Za-z0-9]", "-", str(own))
    if not folder.is_dir():
        return {"not_found": str(folder)}
    began = datetime.fromisoformat(since).timestamp()
    mine_at = _forms(own)
    outside = [*_forms(tables.ROOT), *_forms(tables.CACHE), *_forms(plant.DESK),
               *_forms(plant.PEOPLE), ".cache", "../", "~"]  # fmt: skip
    found: Json = {"transcripts": [], "tool_calls": 0, "outside_its_folder": [],
                   "tokens": dict.fromkeys(("input_tokens", "output_tokens",
                                            "cache_read_input_tokens"), 0)}  # fmt: skip
    waits = own / ".person-wait.jsonl"  # written by the launcher while the session cannot resume
    if waits.is_file():
        found["waits"] = [json.loads(x) for x in waits.read_text("utf-8").splitlines()]
    (to / "person").mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.glob("*.jsonl")):
        if path.stat().st_mtime < began:
            continue
        shutil.copy2(path, to / "person" / path.name)
        found["transcripts"].append({"file": path.name, "sha256": tables.sha256(path.read_bytes())})
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = row.get("message") if isinstance(row, dict) else None
            if not isinstance(message, dict):
                continue
            for k in found["tokens"]:
                found["tokens"][k] += (message.get("usage") or {}).get(k) or 0
            for part in message.get("content") or []:
                if not isinstance(part, dict) or part.get("type") != "tool_use":
                    continue
                found["tool_calls"] += 1
                given = part.get("input") if isinstance(part.get("input"), dict) else {}
                where = {k: v for k, v in given.items() if k in PLACES}
                for text in _strings(where):
                    low = text.lower().replace("\\", "/")
                    # its own folder, not one whose name only begins the same
                    mine = any(f"{d}/" in f"{low}/" for d in mine_at) and "../" not in low
                    if any(o in low for o in outside) and not mine:
                        found["outside_its_folder"].append(
                            {"file": path.name, "tool": part.get("name"), "text": text[:200]}
                        )
    return found


def _lines(path: Path, rows: list[Json]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def save(
    folder: Path, meta: Json, spaces: list[Json], own: list[Json], products: Json,
    kept: list[Json], package: bytes | None, clean: bytes | None = None,
) -> Json:  # fmt: skip
    """Write one run, the same files whoever made it. ``run.json`` comes last: a folder without
    it is counted as a broken run."""
    folder.mkdir(parents=True, exist_ok=True)
    # what came back first: a tree that cannot be built leaves them, and no run.json
    _lines(folder / "records.jsonl", [r for w in spaces for r in w["records"]])
    _lines(folder / "answers.jsonl", kept)
    write_json(folder / "products.json", products)
    if package:
        (folder / "package.zip").write_bytes(package)
    if clean:
        (folder / "published.parquet").write_bytes(clean)
    tree = trace.build(spaces, own)
    checked = trace.check(tree, spaces, products.get("usage"))
    trace.keep(tree, folder)
    turns = [e for e in tree if e["kind"] == "turn"]
    used: dict[str, Json] = {}
    for e in turns:
        held = used.setdefault(
            e["workspace"], dict.fromkeys(("input_tokens", "output_tokens", "cached_tokens"), 0)
        )
        for k in held:
            held[k] += (e["tokens"] or {}).get(k) or 0
    for held in used.values():
        held["usd"] = round(trace.usd(held), 4)
        held["usd_if_cached_is_cheaper"] = round(trace.usd(held, cached=True), 4)
    inputs = meta.get("inputs")
    if inputs:  # the seal the run decided, kept beside what it was handed
        from logos_eval.plain_agent import seal  # here: the plain agent's arm imports this module

        records = [r for w in spaces for r in w["records"]]
        inputs = inputs | {"sealed_rows": seal.logos_seal(records, inputs.get("rows") or 0)}
    body = {
        **meta,
        "workspaces": [
            {"id": w["id"], "kind": w["kind"], "records": len(w["records"]),
             "last_seq": w.get("last_seq")}
            for w in spaces
        ],
        "failed_turns": sum(e["status"] == "failed" for e in turns),
        "models": sorted({f"{e['role']}: {e['model']}" for e in turns}),
        "prompt_sha256": [
            r["payload"]["digest"] for w in spaces for r in w["records"]
            if r["kind"] == "context.assembled" and r["payload"].get("digest")
        ],
        "used": used,
        "usd": round(sum(u["usd"] for u in used.values()), 4),
        "input_setup_usd": round(
            sum(u["usd"] for k, u in used.items() if k in (meta.get("input_setup") or [])), 4
        ),
        "package_sha256": hashlib.sha256(package).hexdigest() if package else None,
        "package_mb": round(len(package) / 1e6, 3) if package else None,
        "tools": tools_of(spaces),
        **({"inputs": inputs} if inputs else {}),
        **checked,
        # the run's own limitations, then those the check of the trace names
        "limitations": [*(meta.get("limitations") or []), *(checked.get("limitations") or [])],
    }  # fmt: skip
    write_json(folder / "run.json", body)
    return body


def given_of(code: str) -> Json | None:
    """What stands in for the Workspaces before the first of a run: the standard input of the
    case, with the seal its key records (``spec["seal"]``, None when it records none) and why
    the unit of a row cannot be known, when the case says so (``spec["unit_unknown"]``)."""
    given = read_json(plant.KEYS / code / "input.json")
    key = plant.KEYS / code / "key.json"
    if given is not None and key.is_file():
        spec = read_json(key)["spec"]
        given = {**given, "seal": spec.get("seal"), "unit_unknown": spec.get("unit_unknown")}
    return given


async def play(
    code: str, client: httpx.AsyncClient, *, max_usd: float, first: str = "data",
    last: str = "execution",
    person: Callable[[Path], Person] = Person, poll_s: float = POLL_S,
    patience_s: float = PATIENCE_S, batch: Json | None = None, cell: str | None = None,
) -> Json:  # fmt: skip
    """Run the case of a desk from the Workspace ``first`` to ``last``; what its ``run.json``
    holds. A run starts at Data, Question or Design: Execution only reads a locked design.
    ``batch``: the batch ledger this run counts in; ``cell``: the registered cell of its matrix
    the run is for, known before it starts (``matrix.match``); both kept in ``run.json``."""
    desk = plant.DESK / code
    if not (desk / "desk.json").is_file():
        raise plant.CaseError(f"no desk {code}")
    given = given_of(code) if first != "data" else None
    if first not in ("data", "question", "design") or WORKSPACES.index(last) < WORKSPACES.index(
        first
    ):
        raise plant.CaseError(f"a run cannot go from {first} to {last}")
    if first != "data" and (given is None or (first == "design" and "design" not in given)):
        raise plant.CaseError(f"the case of {code} has no standard input to start at {first}")
    run_id = f"{datetime.now(UTC):%m%d-%H%M%S}-{secrets.token_hex(2)}"
    platform = Platform(client)
    asked_in, given_to_person = plant.person_folder(code, run_id)
    run = Run(platform, person(asked_in), desk, max_usd, poll_s=poll_s, patience_s=patience_s)
    data = (desk / read_json(desk / "desk.json")["file"]).read_bytes()
    meta: Json = {
        "id": run_id, "desk": code, "from": first, "until": last, "started": now(), **system(),
        "file_sha256": tables.sha256(data), "inputs": inputs_of(code, given),
        "max_usd": max_usd, "batch": batch, "cell": cell,
        "person_given": given_to_person,
        # the Workspaces that only stand in for the input of a run that starts later
        "input_setup": [] if first == "data" else ["data"],
        "limitations": list(LIMITATIONS),
    }  # fmt: skip
    ended, why = "finished", None
    watch = usage.platform(container_of(str(client.base_url)), usage.data_sandboxes)
    watch.start()
    try:
        await platform.sign_in()
        run.project = (await platform.post("/projects", name=f"Study {run_id}"))["id"]
        await run.walk(first, last, given)
    except Stopped as stop:
        ended, why = stop.how, stop.why
    except Refused as refused:
        ended, why = "refused", str(refused)
    except Exception as error:  # whatever broke, the run is kept and counted
        ended, why = "crashed", f"{type(error).__name__}: {error}"[:300]
    if ended != "finished":
        for space in run.spaces.values():
            await _quiet(platform, space)
    lost = await run.leave()
    watch.stop()
    taken = watch.result((batch or {}).get("open_runs"))
    meta |= {"usage": taken, "peak_ram_mb": taken["peak_ram_mb"]}
    meta["platform_setup"] = await platform_setup(platform, run.products, str(client.base_url))
    spaces = [
        {
            "id": s.id,
            "kind": s.kind,
            "records": s.records,
            "last_seq": s.last_seq,
            "phase": (run.products[s.kind].get("phases") or {}).get("current"),
        }
        for s in run.spaces.values()
    ]
    kept = run.person.kept
    meta |= {
        "ended": ended, "why": why, "finished": now(), "project": run.project, "not_read": lost,
        "person": person_session(asked_in, meta["started"], RUNS / run_id),
    }  # fmt: skip
    meta["person_model"] = person_models(RUNS / run_id)
    own = own_events(platform.calls, kept, spaces)
    return save(RUNS / run_id, meta, spaces, own, run.products, kept, run.package, run.clean)


async def _quiet(platform: Platform, space: Space) -> None:
    """A run that ended early leaves no agent spending."""
    try:
        for _ in range(5):  # stopping one turn may let another begin
            sessions = await platform.get(f"{space.path}/sessions")
            busy = [s for s in sessions if s["status"] != "idle"]
            if not busy:
                return
            for session in busy:
                await platform.post(f"{space.path}/sessions/{session['id']}/cancel")
            await asyncio.sleep(2)
    except (Refused, httpx.HTTPError):
        return
