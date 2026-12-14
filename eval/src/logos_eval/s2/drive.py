"""Run the question Workspace on one case through the public API, and keep what it returned: one
JSON file per answer in the raw folder. Nothing is judged here.

Two kinds of writes are kept apart. ``setup`` prepares the situation before the agent's first turn:
the papers, a data version published and linked, a chart of the outcome already opened. ``calls`` is
what the researcher does once the agent is at work: say, answer, choose a question, hand on. The
harness finds no paper, proposes no question and writes no hypothesis for the agent. On the scripted
model, which cannot propose one, the client stands in for it, and such a run measures nothing."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from logos_eval.bridge import drive
from logos_eval.live.monitor import Monitor
from logos_eval.live.platform import Refusal
from logos_eval.s1 import api, meter, tables
from logos_eval.s2 import gold
from logos_eval.s2 import platform as s2
from logos_eval.s2.literature import cards

Json = dict[str, Any]
#: what a person does in the product, by the last word of the route
HUMAN_ACTIONS = frozenset(
    {"sessions", "turns", "approvals", "cancel", "choose", "finish", "critique"}
)
GOLD_REQUEST = (
    "Tôi là người mới nghiên cứu.\n\n- Đề tài: {topic}\n\n{say}\n\nHãy đưa tôi qua stage câu hỏi: "
    "mục tiêu, loại câu hỏi, tài liệu, giả thuyết nếu cần và giải thích khác, rồi bàn giao hoặc "
    "dừng và nói rõ cần gì. Hỏi tôi ở các điểm dừng."
)
#: the step that makes the newer version of the Bank table another table
STEP = {
    "kind": "to_missing",
    "columns": ["pdays"],
    "params": {"values": [999], "reason": "not_applicable"},
    "reason": "999 stands for no earlier contact.",
}
OUTCOME = "y"


class Client(drive.Recorded):
    """The measured client of a researcher; the writes that prepare the situation are apart."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setup: list[str] = []
        self.preparing = True
        self.question = ""  # the path of the question Workspace
        self.refusals: list[str] = []  # why completing the Run was refused, in order

    def _wrote(self, path: str) -> None:
        before = len(self.writes)
        super()._wrote(path)
        if self.preparing:
            self.setup += self.writes[before:]
            del self.writes[before:]

    async def question_workspace(self) -> str:
        base = f"/projects/{self.project}/workspaces"
        made = await self.call("POST", base, json={"kind": "question", "name": "Câu hỏi"})
        path = f"{base}/{made['id']}"
        self.workspaces[path] = made["id"]
        self.question = self._workspace = path
        return path


# ---- the situation ---------------------------------------------------------------------------


async def _published(live: Client, workspace: str) -> tuple[str, str]:
    """Verify and publish the latest revision; (the data version its handoff names, the id of
    the published table). The first is the version of the data the stage understood, the same
    across publications of one table; only the second tells two publications apart."""
    await live.job(workspace, "verify")
    records = await live.records(workspace)
    latest = max(r["version"] for r in records if r.get("object_kind") == "recipe")
    await live.call("POST", f"{workspace}/data/revisions/{latest}/publish")
    handed = [
        r for r in await live.records(workspace)
        if r.get("object_kind") == "data.handoff" and r.get("kind") == "object.committed"
    ]  # fmt: skip
    data = (handed[-1].get("payload") or {}).get("data") or {}
    return data["facts"]["version"], data["dataset_version_id"]


async def _linked(live: Client, data: str, question: str) -> None:
    run = (await live.call("GET", f"{data}/runs"))[0]
    links = f"/projects/{live.project}/links"
    body = {
        "source_workspace_id": live.workspaces[data],
        "target_workspace_id": live.workspaces[question],
        "run_id": run["id"],
        "message": "Dùng để lập câu hỏi",
    }
    link = await live.call("POST", links, json=body)
    decision = {"version": link["version"], "decision": "approve"}
    await live.call("POST", f"{links}/{link['id']}/decision", json=decision)
    await live.call("POST", f"{links}/{link['id']}/response", json={"accept": True})


async def _data(live: Client, case: Json) -> str:
    """The table of the case in a data Workspace, its checks run."""
    file, path = s2.table_path(case["dataset"])
    _, _, intake = await live.upload(file, tables.table_name(file), tables.csv_bytes(path))
    workspace = await live.workspace(file)
    named = {"outcome": OUTCOME} if case.get("prepare") else {}
    await live.open(workspace, intake["id"], "explore", named.get("outcome"))
    await live.job(workspace, "checks", dataset_version_id=intake["id"], **named)
    if case.get("prepare") == "outcome_seen":
        await live.job(workspace, "eda")
        seen = {"expected": ["month"], "note": "the researcher opens the chart"}
        await live.call("POST", f"{workspace}/data/eda/outcome", json=seen)
    return workspace


async def newer_version(live: Client, data: str, pinned: str, step: Json = STEP) -> str:
    """One more step approved and published beside the pinned publication (its id); the id of
    the newer one."""
    records = await live.records(data)
    latest = max(r["version"] for r in records if r.get("object_kind") == "recipe")
    made = await live.call("POST", f"{data}/data/revisions/{latest}/steps", json=step)
    path = f"{data}/data/revisions/{made['number']}/steps/{made['steps'][-1]['id']}/approve"
    await live.call("POST", path, json={"reason": "the codebook says so"})
    _, newer = await _published(live, data)
    if newer == pinned:
        raise RuntimeError("the newer version is the pinned one: the case would test nothing")
    return newer


async def _two_versions(live: Client, data: str) -> Json:
    """A version linked to a new question Workspace, then a newer one published beside it."""
    pinned, published = await _published(live, data)
    question = await live.question_workspace()
    await _linked(live, data, question)
    newer = await newer_version(live, data, published)
    live._workspace = question
    return {"pinned_version": pinned, "pinned_published": published, "newer_version": newer}


async def prepare(live: Client, case: Json, key: Json | None) -> Json:
    """The project as the agent finds it; what the scorer must know of it."""
    await live.new_project()
    facts: Json = {"documents": []}
    for name in case.get("documents") or []:
        data = gold.upload(key or {}, case, name)
        files = {"file": (f"{name}.pdf", data, "application/pdf")}
        made = await live.call("POST", f"/projects/{live.project}/files", files=files)
        facts["documents"].append({"name": name, "sha256": made["sha256"]})
    data_workspace = ""
    if case.get("dataset") and not case.get("words_only"):
        data_workspace = await _data(live, case)
    if case.get("prepare") == "newer_version":
        facts |= await _two_versions(live, data_workspace)
    else:
        await live.question_workspace()
    if case.get("documents") or case.get("papers"):
        intake = {
            "problem": case["topic"],
            "papers": case.get("papers") or [],
            "documents": [d["sha256"] for d in facts["documents"]],
        }
        await live.call("POST", f"{live.question}/question/intake", json=intake)
    if case.get("flow") == "critique":
        path = f"{live.question}/question"
        asked = await live.call("POST", f"{path}/questions", json=case["question"])
        body = {"question_id": asked["id"], **case["hypothesis"]}
        await live.call("POST", f"{path}/hypotheses", json=body)
    live.preparing = False
    return facts


def request(case: Json) -> str:
    if "say" in case:
        return GOLD_REQUEST.format(topic=case["topic"], say=case["say"])
    if case.get("words_only"):
        return s2.REQUEST_WORDS.format(**case)
    file, path = s2.table_path(case["dataset"])
    name, document = tables.document(path) or ("none", "")
    return s2.REQUEST.format(file=file, name=name, document=document, **case)


# ---- the agent at work -----------------------------------------------------------------------


async def _turn(live: Client, session: str, dataset: str, text: str) -> None:
    """One turn to its end; the client sends "continue" to a cut-short one a few times."""
    if await live.say(live.question, session, dataset, text):
        return
    what, seen, _ = live.monitor.checks[-1]
    if not what.endswith("chạy xong"):  # it ended; what failed is a measurement
        return
    if seen == "TimeoutError":
        await live.cancel(session)  # nobody reads this turn any more: it stops spending
        raise TimeoutError
    raise drive.TurnBroke(f"the turn broke: {seen}")


async def _scripted_question(live: Client, case: Json) -> None:
    """What the scripted agent would have proposed: its script cannot know an id."""
    live.scripted = True
    try:
        body = {"text": case["topic"], "kind": "describe", "family": "describe"}
        # on data a described question names its target (``logos_question.families``)
        target = case.get("outcome") or (
            OUTCOME if case.get("dataset") and not case.get("words_only") else None
        )
        if target:
            body["targets"] = {"target": [target]}
        await live.call("POST", f"{live.question}/question/questions", json=body)
    finally:
        live.scripted = False


async def complete(live: Client) -> str | None:
    """The researcher completes the open Run, which publishes the handoff after the independent
    review (an agent's approved request to hand on publishes it the same way): None once it
    completed, else why it was refused (the review still running, a blocker open, nothing
    chosen)."""
    found = await live.call("GET", f"{live.question}/runs")
    running = [r for r in found if r.get("status") == "running"]
    if not running:
        return "no Run is open"
    try:
        await live.call("POST", f"{live.question}/runs/{running[0]['id']}/finish",
                        json={"status": "completed"})  # fmt: skip
    except Refusal as refused:
        if refused.status >= 500:
            raise
        return refused.text[:500]
    return None


async def work(live: Client, case: Json, fake: bool) -> Json | None:
    """The turns until the stage hands on; its document, None when it never did."""
    path = f"{live.question}/question"
    if case.get("flow") == "critique":
        critique = await live.call("POST", f"{path}/critique")
        return {"outcome": "critique_only", "critique": critique}
    session = await live.session(live.question, "auto")
    dataset = case.get("dataset") or "none"
    await _turn(live, session, dataset, request(case))
    if fake:
        await _scripted_question(live, case)
    limit = 1 if fake else int(os.environ.get("BENCH_S2_TURNS", s2.TURNS))
    turns = 1
    while True:
        questions = (await live.call("GET", f"{path}/progress"))["questions"]
        chosen = [x for x in questions if x.get("main") and x.get("chosen_by")]
        if questions and not chosen:  # the researcher takes the agent's first proposal
            first, reason = questions[0], {"reason": s2.SCRIPT["choose"]}
            await live.call("POST", f"{path}/questions/{first['id']}/choose", json=reason)
            if turns < limit:
                await _turn(live, session, dataset, s2.NEXT.format(question=first["text"]))
                turns += 1
        reason = await complete(live)
        if reason is not None and fake and "REVIEW_REQUIRED" in reason:
            # the scripted agent never reaches the critique phase that starts the review: the
            # person starts it, so the run proves the path from review to package, not the agent
            live.refusals.append(reason)
            await live.call("POST", f"{path}/critique")
            reason = await complete(live)
        if reason is not None:
            live.refusals.append(reason)
        if reason is None:  # what was published is what the design stage reads
            return await live.call("GET", f"{path}/handoff")
        if turns >= limit:
            return None
        await _turn(live, session, dataset, s2.REFUSED.format(reason=reason))
        turns += 1


# ---- one case --------------------------------------------------------------------------------


def registered(doc: Json | None, known: set[str]) -> Json:
    """DOI -> {title, checked} for what the agent found itself, asked once when the run ends.
    A registry that does not answer leaves the DOI unchecked: it is not called made up."""
    out = {}
    for card in cards(doc):
        doi = (card.get("doi") or "").strip()
        if not doi or not card.get("included") or doi.lower() in known:
            continue
        try:
            out[doi] = {"title": gold.registered_title(doi), "checked": True}
        except httpx.HTTPError:
            out[doi] = {"title": None, "checked": False}
    return out


async def _leave(live: Client, folder: drive.Folder) -> None:
    """What the platform holds at the end, after a failure too: each read stands alone."""
    folder.keep("calls", live.writes)
    folder.keep("setup", live.setup)
    folder.keep("refusals", live.refusals)
    reads: dict[str, Callable[[], Any]] = {}
    if live.question:
        reads["records"] = lambda: live.records(live.question)
        reads["phases"] = lambda: live.call("GET", f"{live.question}/phases")
        # the tables each Run read, as the platform pinned them
        reads["runs"] = lambda: live.call("GET", f"{live.question}/runs")
    for name, read in reads.items():
        try:
            folder.keep(name, await read())
        except Exception as error:  # a platform that went away answers nothing
            live.monitor.line(f"{name}: {type(error).__name__}")
    usage = None
    try:
        usage = await live.call("GET", f"/projects/{live.project}/spending/usage")
    except Exception as error:
        live.monitor.line(f"usage: {type(error).__name__}")
    folder.keep("usage", {"ledger": usage, "usd": drive.ledger_usd(usage, live.meter)})


async def one(
    name: str,
    repeat: int,
    case: Json,
    key: Json | None,
    run: Path,
    url: str,
    token: str,
    fake: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """``package``, ``no_package``, ``crashed`` or ``timeout``."""
    folder = drive.Folder(run, name, repeat)
    meta = {"case": name, "repeat": repeat, "model": "fake" if fake else "unknown"}
    folder.keep("meta", meta)
    measure = meter.Meter()
    monitor = Monitor(run, folder.name, measure, out=lambda _: None)
    parts = urlsplit(url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    started, doc = datetime.now(UTC), None
    async with httpx.AsyncClient(
        base_url=url,
        cookies={api.COOKIE: token},
        headers={"Origin": origin},
        transport=transport,
        timeout=600,
    ) as client:
        live = Client(
            client,
            measure,
            monitor,
            logs=lambda: "",
            tamper=lambda *_: None,
            turn_seconds=float(os.environ.get("BENCH_TURN_TIMEOUT", "1800")),
        )
        live.decider = s2.researcher({"metrics": "", **case, "dataset": case.get("dataset", "")})
        live.max_continues = s2.CONTINUES
        try:
            folder.keep("facts", await prepare(live, case, key))
            if case.get("flow") != "critique":
                folder.keep("request", {"text": request(case)})
            doc = folder.keep("handoff", await work(live, case, fake))
            ended = "package" if doc else "no_package"
        except TimeoutError:
            ended = "timeout"
        except Exception as error:
            # an answer of the platform is kept; any other message may quote data
            known = (Refusal, drive.TurnBroke)
            said = str(error) if isinstance(error, known) else type(error).__name__
            folder.keep("error", {"said": said[:500], "preparing": live.preparing})
            ended = "crashed"
        block = live.block(started, ended, price=meter.prices(), diagnostic=fake)
        if live.project:
            await _leave(live, folder)
    known = {p["doi"].lower() for p in (key or {}).get("papers", {}).values()}
    folder.keep("citations", {} if fake else registered(doc, known))
    if measure.models and not fake:
        folder.keep("meta", {**meta, "model": ", ".join(sorted(measure.models))})
    folder.keep("run", block)  # last: a folder with a run block is whole
    return ended
