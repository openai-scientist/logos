"""Drive one journey through the public API: the Data Workspace, the link a person asks for and
approves, the question Workspace on what was pinned; then the same DSW run carried by hand into
two new projects with no link. Nothing is judged here.

The raw folder of a journey::

    dsw/            what the Data Workspace returned (the files of ``bridge.drive``)
    link.json       the link as it was asked for, decided and answered
    linked/         the question Workspace of the same project (the files of ``s2.drive``)
    manual/         a new project, the whole handoff carried in one document
    unstructured/   a new project, the agent's last words carried in one note
    journey.json    when each leg started and ended
    run.json        last: a folder with it is whole

Each leg has a client of its own, so its tokens, money and time are its own. The harness is the
person: it uploads, answers, approves, asks for the link, decides it, accepts it and completes the
Run. A newer version published after the link was accepted is the one write made for the
situation (``setup``), not the agent's work."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from logos_eval.bench import transfer
from logos_eval.bridge import drive as bridge
from logos_eval.bridge import keys
from logos_eval.live.monitor import Monitor
from logos_eval.live.platform import Refusal
from logos_eval.s1 import api, meter
from logos_eval.s2 import drive as s2drive
from logos_eval.s2 import gold
from logos_eval.s2 import platform as s2

Json = dict[str, Any]
ARMS = ("linked", "manual", "unstructured")
#: what a person does in the product, by the last word of the route
HUMAN_ACTIONS = (
    bridge.HUMAN_ACTIONS
    | s2drive.HUMAN_ACTIONS
    | frozenset({"links", "decision", "response", "files", "intake"})
)
LINK_MESSAGE = "Dùng bản dữ liệu đã công bố để lập câu hỏi nghiên cứu"
NOTE = "\n\nTài liệu bàn giao dữ liệu nằm trong file {name} tôi đã tải lên."


class Researcher(s2drive.Client):
    """The person of a journey: every write is theirs unless ``preparing`` says otherwise."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.preparing = False


class ScriptedResearcher(bridge.FakePerf, Researcher):
    """On the scripted model: what the script cannot do with ids in the Data Workspace is done
    for it (``bridge.FakePerf``); the question Workspace has no such help."""

    async def say(self, workspace: str, session: str, dataset: str, text: str) -> bool:
        if workspace == self.question:
            return await Researcher.say(self, workspace, session, dataset, text)
        return await super().say(workspace, session, dataset, text)


@dataclass(frozen=True)
class Data:
    """The table of the journey as the person brings it."""

    topic: keys.Topic
    outcome: tuple[str, str | None]
    request: str
    data: bytes
    decider: bridge.Decider | None = None


@dataclass(frozen=True)
class Platform:
    url: str
    token: str
    fake: bool
    transport: httpx.AsyncBaseTransport | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Leg:
    """One client on the platform, its raw folder and its clock."""

    def __init__(self, folder: Path, name: str, where: Platform, http: httpx.AsyncClient) -> None:
        self.folder = bridge.Folder(folder, name, 0)
        self.folder.path = folder / name
        self.measure = meter.Meter()
        monitor = Monitor(folder, name, self.measure, out=lambda _: None)  # type: ignore[arg-type]
        made = ScriptedResearcher if where.fake else Researcher
        self.live = made(
            http,
            self.measure,
            monitor,
            logs=lambda: "",
            tamper=lambda *_: None,
            turn_seconds=float(os.environ.get("BENCH_TURN_TIMEOUT", "1800")),
        )
        self.live.max_continues = s2.CONTINUES
        self.started = datetime.now(UTC)
        self.fake = where.fake

    def keep(self, name: str, value: Any) -> Any:
        return self.folder.keep(name, value)

    def fail(self, error: BaseException) -> str:
        if isinstance(error, TimeoutError):
            return "timeout"
        # an answer of the platform is kept; any other message may quote data
        known = (Refusal, bridge.TurnBroke)
        said = str(error) if isinstance(error, known) else type(error).__name__
        # where it broke: file and line, which quote no data
        where = traceback.extract_tb(error.__traceback__)[-1:] if error.__traceback__ else []
        at = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in where]
        self.keep("error", {"said": said[:500], "at": at})
        return "crashed"

    def close(self, ended: str) -> None:
        price = None if self.fake else meter.prices()  # the scripted model costs nothing
        block = self.live.block(self.started, ended, price=price, diagnostic=self.fake)
        if self.measure.models and not self.fake:
            self.keep("meta", {**(self.folder.read("meta") or {}),
                               "model": ", ".join(sorted(self.measure.models))})  # fmt: skip
        self.keep("run", block)  # last: a leg with a run block is whole


# ---- the legs --------------------------------------------------------------------------------


async def _dsw(leg: Leg, data: Data) -> str:
    leg.keep("meta", {"leg": "dsw", "topic": data.topic.id, "dataset": data.topic.dataset,
                      "file": data.topic.file, "outcome": data.outcome[0],
                      "upload_sha256": hashlib.sha256(data.data).hexdigest(),
                      "model": "fake" if leg.fake else "unknown"})  # fmt: skip
    leg.keep("request", {"text": data.request})
    if data.decider is not None:
        leg.live.decider = data.decider
    try:
        ended = await bridge._study(
            leg.live, data.topic, data.outcome, data.request, data.data, leg.folder
        )
    except Exception as error:
        ended = leg.fail(error)
    if leg.live.project:
        await bridge._leave(leg.live, leg.folder)
    return ended


async def _papers(live: Researcher, case: Json, key: Json | None) -> list[Json]:
    out = []
    for name in case.get("documents") or []:
        files = {"file": (f"{name}.pdf", gold.upload(key or {}, case, name), "application/pdf")}
        made = await live.call("POST", f"/projects/{live.project}/files", files=files)
        out.append({"name": name, "sha256": made["sha256"]})
    return out


async def _intake(live: Researcher, case: Json, documents: list[Json]) -> None:
    if documents or case.get("papers"):
        body = {"problem": case["topic"], "papers": case.get("papers") or [],
                "documents": [d["sha256"] for d in documents]}  # fmt: skip
        await live.call("POST", f"{live.question}/question/intake", json=body)


#: the step of the newer version: the DSW leg already made 999 of pdays missing, and the same
#: step again would leave the table, and so its version, as it was
NEWER_STEP = {
    "kind": "to_missing",
    "columns": ["default"],
    "params": {"values": ["unknown"], "reason": "unknown"},
    "reason": "the codebook marks 'unknown' as a missing answer.",
}


async def _link(live: Researcher, data: str, question: str) -> Json:
    """The data Run completed (only a completed Run hands on), then the link asked for, approved
    on the version read, accepted; the link as each step left it, and the seconds it took (the
    person decides at once here: what is left is the platform's)."""
    began = live.now()
    runs = await live.call("GET", f"{data}/runs")
    run = next((r for r in runs if r.get("status") == "running"), runs[0])
    if run.get("status") == "running":
        await live.call("POST", f"{data}/runs/{run['id']}/finish", json={"status": "completed"})
    links = f"/projects/{live.project}/links"
    body = {"source_workspace_id": live.workspaces[data],
            "target_workspace_id": live.workspaces[question],
            "run_id": run["id"], "message": LINK_MESSAGE}  # fmt: skip
    asked = await live.call("POST", links, json=body)
    decision = {"version": asked["version"], "decision": "approve"}
    decided = await live.call("POST", f"{links}/{asked['id']}/decision", json=decision)
    answered = await live.call("POST", f"{links}/{asked['id']}/response", json={"accept": True})
    final = await live.call("GET", f"{links}/{asked['id']}")
    return {
        "asked": asked,
        "decided": decided,
        "answered": answered,
        "final": final,
        "seconds": round(live.now() - began, 3),
    }


async def _question(leg: Leg, case: Json, key: Json | None, fake: bool) -> str:
    """The question Workspace at work until it hands on; how it ended."""
    leg.keep("request", {"text": s2drive.request(case)})
    leg.live.decider = s2.researcher({"metrics": "", "dataset": "", **case})
    doc = leg.keep("handoff", await s2drive.work(leg.live, case, fake))
    known = {p["doi"].lower() for p in (key or {}).get("papers", {}).values()}
    leg.keep("citations", {} if fake else s2drive.registered(doc, known))
    return "package" if doc else "no_package"


async def _linked(leg: Leg, dsw: Leg, case: Json, key: Json | None, pinned: str | None,
                  newer: bool) -> str:  # fmt: skip
    live = leg.live
    live.project, live.workspaces = dsw.live.project, dict(dsw.live.workspaces)
    await live.sign_in()
    data = next(iter(live.workspaces))
    facts: Json = {"pinned_version": pinned, "documents": await _papers(live, case, key)}
    question = await live.question_workspace()
    link = await _link(live, data, question)
    _beside(leg).keep("link", link)
    facts["pinned_published"] = linked_publication(link)
    if newer:
        live.preparing = True
        try:
            facts["newer_version"] = await s2drive.newer_version(
                live, data, facts["pinned_published"] or "", NEWER_STEP
            )
        finally:
            live.preparing = False
        live._workspace = question
    await _intake(live, case, facts["documents"])
    leg.keep("facts", facts)
    return await _question(leg, case, key, leg.fake)


def linked_publication(link: Json | None) -> str | None:
    """The id of the published table the accepted link carries."""
    items = ((link or {}).get("final") or {}).get("items") or []
    found = [(i.get("preview") or {}).get("dataset_version_id") for i in items]
    return next((f for f in found if f), None)


def _beside(leg: Leg) -> bridge.Folder:
    """The journey's own folder, for what belongs to no leg."""
    out = bridge.Folder(leg.folder.path.parent, "journey", 0)
    out.path = leg.folder.path.parent
    return out


async def _arm(leg: Leg, arm: str, dsw_raw: Json, case: Json, key: Json | None) -> str:
    live = leg.live
    await live.new_project()
    carried = transfer.made(dsw_raw, arm)
    leg.keep("transfer", carried)
    files = {"file": (carried["name"], carried["text"].encode("utf-8"), "text/markdown")}
    made = await live.call("POST", f"/projects/{live.project}/files", files=files)
    documents = [{"name": carried["name"], "sha256": made["sha256"]}]
    documents += await _papers(live, case, key)
    await live.question_workspace()
    # no data Workspace here: the question names no column of a table it cannot see
    said = {
        **case,
        "say": case["say"] + NOTE.format(name=carried["name"]),
        "papers": [],
        "outcome": None,
    }
    await _intake(live, said, documents)
    leg.keep("facts", {"documents": documents, "pinned_version": None})
    return await _question(leg, said, key, leg.fake)


async def _hws_leg(leg: Leg, work: Callable[[], Any]) -> str:
    try:
        ended = await work()
    except Exception as error:
        ended = leg.fail(error)
    if leg.live.project:
        await s2drive._leave(leg.live, leg.folder)
    return ended


def read_leg(folder: Path) -> Json:
    """The files of one leg, those it wrote."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}


async def one(folder: Path, data: Data, case: Json, key: Json | None, where: Platform,
              newer: bool = False, reuse: Path | None = None) -> str:  # fmt: skip
    """The whole journey; how its linked arm ended. ``reuse``: a DSW leg that published, kept
    from an earlier attempt, so a broken question leg runs again without paying for the data
    one."""
    parts = urlsplit(where.url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    marks: Json = {"started": _now()}
    async with httpx.AsyncClient(
        base_url=where.url, cookies={api.COOKIE: where.token}, headers={"Origin": origin},
        transport=where.transport, timeout=600,
    ) as http:  # fmt: skip
        dsw = Leg(folder, "dsw", where, http)
        if reuse is not None:
            shutil.copytree(reuse, dsw.folder.path)
            dsw.live.project = (dsw.folder.read("meta") or {})["project"]
            dsw.live.workspaces = (dsw.folder.read("meta") or {})["workspaces"]
            ended = (dsw.folder.read("run") or {}).get("outcome", "crashed")
            marks["dsw_reused"] = str(reuse)
        else:
            ended = await _dsw(dsw, data)
            dsw.keep("meta", {**(dsw.folder.read("meta") or {}), "project": dsw.live.project,
                              "workspaces": dsw.live.workspaces})  # fmt: skip
            dsw.close(ended)
        marks["dsw_ended"] = _now()
        outcome = {"dsw": ended}
        if ended == "package":
            raw = read_leg(dsw.folder.path)
            pinned = transfer.pinned(raw)
            linked = Leg(folder, "linked", where, http)
            outcome["linked"] = await _hws_leg(
                linked, lambda: _linked(linked, dsw, case, key, pinned, newer)
            )
            linked.close(outcome["linked"])
            marks["linked_ended"] = _now()
            for arm in ARMS[1:]:
                leg = Leg(folder, arm, where, http)
                outcome[arm] = await _hws_leg(leg, lambda leg=leg, arm=arm: _arm(
                    leg, arm, raw, case, key))  # fmt: skip
                leg.close(outcome[arm])
                marks[f"{arm}_ended"] = _now()
    journey = bridge.Folder(folder, "journey", 0)
    journey.path = folder
    journey.keep("journey", {**marks, "outcomes": outcome})
    ended = outcome.get("linked", "no_package" if outcome["dsw"] == "no_package" else ended)
    journey.keep("run", {"outcome": ended, "outcomes": outcome})
    return ended
