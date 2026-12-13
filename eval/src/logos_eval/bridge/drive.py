"""Run the Data Workspace on the table of each topic through the public API, and keep what it
returned: one JSON file per response under ``<run>/raw/<topic>.<repeat>/``, written as it arrives.
Nothing is judged here; ``project`` reads these files.

The harness is the researcher and nothing more: it opens the table, runs the checks as a Run does
(with no outcome, so nothing looks at it before the seal), sends the request, answers and approves.
To decide the seal, to verify the work and ask for the publication is the agent's; a run whose
agent asks for none ends with no package. Every write the harness makes is kept (``calls``).

A topic that fails leaves what it had and a package ``crashed`` or ``timeout``, and the next one
starts. The same run started again skips the topics that finished."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from logos_eval.bridge import keys, transform
from logos_eval.bridge.project import project
from logos_eval.live.fake_model import FakeLive
from logos_eval.live.monitor import Monitor
from logos_eval.live.perf_live import PerfLive
from logos_eval.live.platform import Refusal
from logos_eval.s1 import api, key, meter, planted, tables
from logos_eval.s1.key import BenchError
from logos_eval.trust.package import ROUNDS

ROOT = key.CACHE.parents[2]
SPLIT = ROOT / "eval" / "trust" / "split.json"
DEVELOPMENT, CONFIRM = ROUNDS
PURPOSE = "predict_or_test"
#: the request of S1 for a table that belongs to no research topic
PLAIN_TOPIC = ("Dự đoán {outcome}", "5-fold cross-validation")
#: (dataset, approval request) -> the decision of the simulated researcher
Decider = Callable[[str, dict[str, Any]], dict[str, Any]]


#: the writes a person makes in the product, by the last word of the route
HUMAN_ACTIONS = frozenset({
    "projects", "datasets", "workspaces", "open", "checks", "seal", "sessions", "turns",
    "approvals", "cancel",
})  # fmt: skip
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}|\d+", re.IGNORECASE)


class Recorded(PerfLive):
    """The measured client, with the name of every write it makes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.writes: list[str] = []
        self.scripted = False

    def _wrote(self, path: str) -> None:
        if not self.scripted:
            words = [w for w in path.split("?")[0].split("/") if w and not UUID.fullmatch(w)]
            self.writes.append(words[-1])

    async def call(self, method: str, path: str, **body: Any) -> Any:
        if method != "GET":
            self._wrote(path)
        return await super().call(method, path, **body)

    async def post(self, path: str, **body: Any) -> Any:
        self._wrote(path)
        return await super().post(path, **body)


class TurnBroke(RuntimeError):
    """A turn the platform stopped, with the reason it named (``provider_unavailable``, a code
    and the tries): a reason of the platform, which quotes no data, so a report keeps it and a
    failure of the infrastructure reads apart from one of the agent."""


class FakePerf(FakeLive, Recorded):
    """The client of a run on the scripted model. The script cannot know the id of a step nor the
    number of a revision, so what it would do with them is done for it here: these writes are the
    scripted agent's, not the harness's."""

    async def say(self, workspace: str, session: str, dataset: str, text: str) -> bool:
        self.scripted = True
        try:
            await self.job(workspace, "seal", method="random", fraction=0.2)
        finally:
            self.scripted = False
        if not await super().say(workspace, session, dataset, text):
            return False
        self.scripted = True
        try:
            await self.job(workspace, "verify")
            revisions = [
                r["version"]
                for r in await self.records(workspace)
                if r.get("object_kind") == "recipe"
            ]
            path = f"{workspace}/data/revisions/{max(revisions)}/publish"
            try:
                await self.call("POST", path)
            except Refusal as error:
                if error.status != 409:
                    raise
        finally:
            self.scripted = False
        return True

    async def approve_proposed(self, workspace: str) -> None:
        self.scripted = True
        try:
            await super().approve_proposed(workspace)
        finally:
            self.scripted = False


@dataclass(frozen=True)
class Options:
    run: Path  # the folder of this run
    raw: Path  # where the files of the keys are
    repeats: int = 1
    transform: str | None = None
    fake: bool = False
    max_usd: float | None = None
    round: str = DEVELOPMENT
    again: bool = False


# ---- what may run ----------------------------------------------------------------------------


def held_out() -> set[str]:
    return set(json.loads(SPLIT.read_text(encoding="utf-8"))["topics"])


def chosen(tier: str, wanted: Iterable[str], round_: str) -> list[keys.Topic]:
    """The topics of one round: the held-out ones are read in the confirmation round only."""
    known, held = keys.topics(tier), held_out()
    wanted = list(dict.fromkeys(wanted))
    unknown = [t for t in wanted if t not in known]
    if unknown:
        raise BenchError(f"no topic {', '.join(unknown)} in tier {tier}")
    other = [t for t in wanted if (t in held) != (round_ == CONFIRM)]
    if other and round_ == CONFIRM:
        raise BenchError(f"--round confirm runs held-out topics only, not {', '.join(other)}")
    if other:
        raise BenchError(f"held out until the confirmation round: {', '.join(other)}; "
                         "they need --round confirm")  # fmt: skip
    found = [t for i, t in known.items() if (i in wanted if wanted else (i in held) == (
        round_ == CONFIRM))]  # fmt: skip
    if not found:
        raise BenchError(f"tier {tier} has no topic in round {round_}")
    return found


def require_limit(fake: bool, max_usd: float | None) -> None:
    if not fake and not (max_usd and max_usd > 0):
        raise BenchError("a real model spends money: give --max-usd, or --fake-model")


def check_files(topics: list[keys.Topic], raw: Path) -> None:
    """The files of the topics are the ones the keys were made on."""
    if any(t.tier == "planted" for t in topics):
        planted.write(raw)
    datasets = {
        t.id: {
            "files": {t.path: t.sha256},
            **({"documentation_sha256": d} if (d := t.documentation_sha256) else {}),
        }
        for t in topics
    }
    problems = key.file_problems({"datasets": datasets}, raw)
    if problems:
        shown = "\n".join(problems[:5])
        raise BenchError(f"{shown}\n{len(problems)} files to fetch first: task bench:s1 -- fetch")


# ---- one topic -------------------------------------------------------------------------------


class Folder:
    """The raw folder of one topic and repeat."""

    def __init__(self, run: Path, topic: str, repeat: int) -> None:
        self.run, self.name = run, f"{topic}.{repeat}"
        self.path = run / "raw" / self.name

    def read(self, name: str) -> Any:
        path = self.path / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def keep(self, name: str, value: Any) -> Any:
        self.path.mkdir(parents=True, exist_ok=True)
        text = json.dumps(value, ensure_ascii=False, indent=1)
        (self.path / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
        return value

    def complete(self) -> bool:
        return (self.read("run") or {}).get("outcome") in ("package", "no_package")

    def set_aside(self) -> int:
        """Move an earlier attempt out of the way; the number of the attempt that starts."""
        if not self.path.is_dir():
            return 1
        attempt = int((self.read("meta") or {}).get("attempt") or 1)
        old = self.run / "attempts" / f"{self.name}.{attempt}"
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(self.path, old)
        return attempt + 1

    def package(self) -> Path:
        made = self.run / "packages" / f"{self.name}.json"
        made.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(project(self.path), ensure_ascii=False, indent=1)
        made.write_text(text, encoding="utf-8", newline="\n")
        return made


def spent(run: Path) -> float:
    """The money of every attempt of this run, earlier starts included."""
    found = [*run.glob("raw/*/usage.json"), *run.glob("attempts/*/usage.json")]
    return sum(json.loads(p.read_text(encoding="utf-8")).get("usd") or 0.0 for p in found)


def ledger_usd(usage: dict[str, Any] | None, measure: meter.Meter) -> float | None:
    """The tokens of the project's ledger at the prices of the run. The ledger also holds what no
    turn shows (the critic), but not which input was cached, so this is an upper bound. A ledger
    without totals falls back to what the stream stated."""
    totals = (usage or {}).get("totals") or {}
    used = [totals.get(f"{k}_tokens") for k in ("input", "output")]
    if None in used:
        return measure.usd()
    price = meter.prices()
    return round((used[0] * price["input"] + used[1] * price["output"]) / 1_000_000, 6)


async def _study(
    live: PerfLive, topic: keys.Topic, outcome: tuple[str, str | None], text: str, data: bytes,
    folder: Folder,
) -> str:  # fmt: skip
    """The whole flow; returns how it ended."""
    column, _ = outcome
    keep = folder.keep
    await live.new_project()
    keep("settings", await live.call("GET", f"/projects/{live.project}/settings"))
    name = tables.table_name(topic.file)
    # named as a person would name them, after the file: the id of the case would tell the
    # agent what the bench put in it (a "faulty" or a "clean" table)
    shown = Path(topic.file).stem
    dataset, raw, intake = await live.upload(shown, name, data)
    keep("raw_version", raw)
    keep("intake", intake)
    workspace = await live.workspace(shown)
    await live.open(workspace, intake["id"], PURPOSE, column)
    await live.job(workspace, "checks", dataset_version_id=intake["id"])
    session = await live.session(workspace, "auto")
    await live.say(workspace, session, topic.dataset, text)
    what, seen, passed = live.monitor.checks[-1]
    if not passed and what.endswith("chạy xong"):  # the client keeps the name of the error only
        if seen != "TimeoutError":
            return "crashed"
        with suppress(Exception):  # nobody reads this turn any more: it stops spending
            await live.cancel(session)
        return "timeout"
    listed = await live.versions(dataset, "published")
    if not listed:
        return "no_package"
    keep("published", max(listed, key=lambda v: v["version_number"]))
    return "package"


async def _leave(live: Recorded, folder: Folder) -> None:
    """What the platform holds at the end, after a failure too: each read stands alone."""
    folder.keep("calls", live.writes)
    reads: dict[str, Callable[[], Any]] = {
        "usage": lambda: live.call("GET", f"/projects/{live.project}/spending/usage")
    }
    if live.workspaces:
        at = list(live.workspaces)[-1]
        reads["records"] = lambda: live.records(at)
        for name in ("findings", "handoff", "steps"):
            reads[name] = lambda name=name: live.call("GET", f"{at}/data/{name}")
        # the phases are the platform's, the same route for every kind of Workspace
        reads["phases"] = lambda: live.call("GET", f"{at}/phases")
    for name, read in reads.items():
        usage = None
        try:
            value = await read()
            if name == "usage":
                usage = value
            else:
                folder.keep(name, value)
        except Exception as error:  # a platform that went away answers nothing
            live.monitor.line(f"{name}: {type(error).__name__}")
        if name == "usage":
            folder.keep(name, {"ledger": usage, "usd": ledger_usd(usage, live.meter)})


async def one(
    topic: keys.Topic, repeat: int, options: Options, url: str, token: str,
    outcome: tuple[str, str | None], text: str, data: bytes,
    transport: httpx.AsyncBaseTransport | None = None, decider: Decider | None = None,
) -> str:  # fmt: skip
    """``decider`` answers for the researcher of a table the scripts of ``person`` do not hold."""
    folder = Folder(options.run, topic.id, repeat)
    attempt = folder.set_aside()
    meta = {
        "topic": topic.id, "tier": topic.tier, "dataset": topic.dataset, "file": topic.file,
        "outcome": outcome[0], "positive": outcome[1], "repeat": repeat, "attempt": attempt,
        "transform": options.transform, "round": options.round,
        "upload_sha256": hashlib.sha256(data).hexdigest(),
        "model": "fake" if options.fake else "unknown",
    }  # fmt: skip
    folder.keep("meta", meta)
    folder.keep("request", {"text": text})
    measure = meter.Meter()
    monitor = Monitor(options.run, folder.name, measure, out=lambda _: None)
    parts = urlsplit(url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    started = datetime.now(UTC)
    async with httpx.AsyncClient(
        base_url=url, cookies={api.COOKIE: token}, headers={"Origin": origin},
        transport=transport, timeout=600,
    ) as client:  # fmt: skip
        live = (FakePerf if options.fake else Recorded)(
            client, measure, monitor,
            logs=lambda: "", tamper=lambda *_: None,
            turn_seconds=float(os.environ.get("BENCH_TURN_TIMEOUT", "1800")),
        )  # fmt: skip
        if decider is not None:
            live.decider = decider
        try:
            ended = await _study(live, topic, outcome, text, data, folder)
        except TimeoutError:
            ended = "timeout"
        except Exception as error:
            # an answer of the platform is kept; any other message may quote data
            said = str(error) if isinstance(error, (Refusal, TurnBroke)) else type(error).__name__
            monitor.line(f"{folder.name}: {said[:200]}")
            ended = "crashed"
        block = live.block(started, ended, price=meter.prices(), diagnostic=options.fake)
        if live.project:
            await _leave(live, folder)
    if measure.models and not options.fake:
        folder.keep("meta", {**meta, "model": ", ".join(sorted(measure.models))})
    folder.keep("run", block)  # last: a folder with a run block is whole
    return ended


# ---- the run ---------------------------------------------------------------------------------


def prepared(
    topic: keys.Topic, options: Options
) -> tuple[tuple[str, str | None], str, bytes] | None:
    """(outcome, request, the bytes to upload); None when nothing says which is the outcome."""
    path = options.raw.joinpath(*topic.path.split("\\"))
    frame = transform.apply(tables.table(path), options.transform)
    document = tables.document(path)
    names = [str(c).strip() for c in frame.columns]  # as the platform reads a header
    outcome = keys.outcome(topic, names, dict([document] if document else []))
    if outcome is None:
        return None
    title, design = topic.title, topic.design
    if title is None or design is None:
        title, design = PLAIN_TOPIC[0].format(outcome=outcome[0]), PLAIN_TOPIC[1]
    name, words = document or ("none", "")
    text = api.request_text([topic.file], topic.file, name, words, (title, design))
    return outcome, text, frame.to_csv(index=False, lineterminator="\n").encode()


def run(
    topics: list[keys.Topic], options: Options, url: str, token: str,
    out: Callable[[str], None] = print, transport: httpx.AsyncBaseTransport | None = None,
) -> int:  # fmt: skip
    """Every repeat of every topic, one line each; 1 when one crashed or ran out of time."""
    require_limit(options.fake, options.max_usd)
    check_files(topics, options.raw)
    failed, dropped = 0, []
    for topic in topics:
        ready = prepared(topic, options)
        if ready is None:
            dropped.append({"topic": topic.id, "reason": "no_outcome"})
            out(f"{topic.id}: dropped, no_outcome")
            continue
        for repeat in range(1, options.repeats + 1):
            folder = Folder(options.run, topic.id, repeat)
            before = folder.read("meta")
            if before is not None:
                same = (before["transform"], before["round"], before["model"] == "fake")
                if same != (options.transform, options.round, options.fake):
                    raise BenchError(f"{options.run.name} ran {folder.name} in another setting: "
                                     "name another --run")  # fmt: skip
                if folder.complete() and not options.again:
                    out(f"{topic.id} {repeat}: already done")
                    continue
            if options.max_usd is not None and spent(options.run) >= options.max_usd:
                out(f"stopped before {topic.id} {repeat}: {spent(options.run):.4f} USD spent, "
                    f"the limit is {options.max_usd}")  # fmt: skip
                _keep_dropped(options.run, dropped)
                return 1
            ended = asyncio.run(one(topic, repeat, options, url, token, *ready, transport))
            failed += ended in ("crashed", "timeout")
            try:
                folder.package()
            except Exception as error:  # the raw is kept: ``project`` may read it again later
                failed += 1
                ended += f", not projected ({type(error).__name__})"
            out(f"{topic.id} {repeat}: {ended}, {spent(options.run):.4f} USD so far")
    _keep_dropped(options.run, dropped)
    return 1 if failed else 0


def _keep_dropped(run_folder: Path, dropped: list[dict[str, str]]) -> None:
    run_folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dropped, indent=1)
    (run_folder / "dropped.json").write_text(text, encoding="utf-8", newline="\n")
