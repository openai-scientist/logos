"""The relay: each stage runs its repeats on the same baton, then hands its last package on.

A run is one folder under ``.cache/chain/runs/<name>``::

    run.json                    what was asked: stages, repeats, model, commit
    <stage>/<repeat>/           the raw of one repeat (``journey.Leg``): run.json last, result.json,
                                cost.json (the project's ledger before and after), faults.json
    design/lock/                the project manager's lock of the last submitted design
    <stage>/baton.json          what the next stage receives; its absence stops the chain
    <stage>/stop.json           why the chain stopped at this stage

The same name goes on with a run: a repeat with a run block is not run again, a stage with a baton
is not run again. Every repeat of a stage reads the same baton, so what differs between them is the
stage's own. The data stage's repeats each have a project of their own; the stages after it work in
the project of the data package they received, each repeat in a Workspace of its own."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from logos_eval.bench import journey
from logos_eval.chain import legs
from logos_eval.s1 import api, meter
from logos_eval.s1.key import ROOT

Json = dict[str, Any]
RUNS = ROOT / ".cache" / "chain" / "runs"
FINISHED = ("package", "no_package", "submitted", "stopped")
#: what the server log says went wrong while a leg ran
FAULTS = {
    "http_5xx": r'"status(_code)?": ?5\d\d|HTTP/1\.1" 5\d\d',
    "deadlock": r"deadlock detected|DeadlockDetectedError",
    "traceback": r"Traceback \(most recent call last\)",
}


@dataclass(frozen=True)
class Plan:
    run: Path
    url: str
    token: str
    fake: bool
    repeats: dict[str, int]
    stages: tuple[str, ...] = legs.STAGES
    max_usd: float | None = None
    container: str | None = None  # the management container, for its log
    ctx: Json = field(default_factory=dict, hash=False)


def write(path: Path, value: Any) -> None:
    """Whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_suffix(path.suffix + ".part")
    half.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    half.replace(path)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def git(*args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return done.stdout.strip()


# ---- money and the log -----------------------------------------------------------------------


async def ledger(live: journey.Researcher) -> Json | None:
    """The project's tokens so far, from its ledger; None when it cannot be read."""
    if not live.project:
        return None
    try:
        usage = await live.call("GET", f"/projects/{live.project}/spending/usage")
    except Exception:
        return None
    totals = (usage or {}).get("totals") or {}
    return {
        "input": int(totals.get("input_tokens") or 0),
        "output": int(totals.get("output_tokens") or 0),
    }


def cost(before: Json | None, after: Json | None, fake: bool) -> Json:
    """What the leg spent: the ledger after less before, at the prices of the run."""
    if after is None:
        return {"input": None, "output": None, "usd": None}
    before = before or {"input": 0, "output": 0}
    made = {k: after[k] - before[k] for k in ("input", "output")}
    price = {"input": 0.0, "output": 0.0} if fake else meter.prices()
    usd = (made["input"] * price["input"] + made["output"] * price["output"]) / 1_000_000
    return {**made, "usd": round(usd, 6)}


def started_at(container: str | None) -> str | None:
    """When the management container last started; a change across a leg is a restart."""
    if not container:
        return None
    done = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.StartedAt}}", container],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done.stdout.strip() or None


STAMP = re.compile(r'\{"timestamp": "([^"+]+)')


def _log_since(container: str, since: str) -> tuple[list[str], bool]:
    """The end of the container's log back to ``since``. After the engine restarted, Docker
    Desktop answers ``--since`` and a plain read from the log before the restart; ``--tail N``
    reads the current one only while N is under its length. N grows until the lines reach back to
    ``since``, or the answer falls back to the old log."""
    stamp = since.replace("Z", "")
    kept: list[str] = []
    kept_last = ""
    for n in (2_000 * 2**k for k in range(10)):
        done = subprocess.run(
            ["docker", "logs", "--tail", str(n), container],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
            check=False,
        )
        if done.returncode != 0:
            return kept, bool(kept)
        lines = (done.stdout + done.stderr).splitlines()
        stamps = [m.group(1) for line in lines if (m := STAMP.match(line))]
        if kept and stamps and stamps[-1] < kept_last:
            return kept, True  # fell back to the log before the restart
        kept = lines
        kept_last = stamps[-1] if stamps else ""
        if not stamps or stamps[0] <= stamp or len(lines) < n:
            return kept, True
    return kept, True


def faults(container: str | None, since: str, started: str | None = None) -> Json:
    """Counts of what went wrong on the server while the leg ran. ``read`` is false when the log
    is out of reach or empty (after a restart of the engine the log can be empty, and zero faults
    in it say nothing); ``restarted`` when the container started again during the leg."""
    if not container:
        return {"read": False}
    lines, read = _log_since(container, since)
    stamp = since.replace("Z", "")
    first = next(
        (i for i, line in enumerate(lines) if (m := STAMP.match(line)) and m.group(1) >= stamp),
        len(lines),
    )
    text = "\n".join(lines[first:]) if read else ""
    now = started_at(container)
    return {
        "read": read and bool(text.strip()),
        "restarted": bool(started and now and now != started),
        **{name: len(re.findall(p, text)) for name, p in FAULTS.items()},
    }


def spent(run: Path) -> float:
    return sum((read(p) or {}).get("usd") or 0.0 for p in run.glob("*/*/cost.json"))


# ---- one leg ---------------------------------------------------------------------------------


async def _leg(
    plan: Plan,
    http: httpx.AsyncClient,
    stage: str,
    name: str,
    baton: Json | None,
    work: Callable[[journey.Leg, Json], Any],
) -> str:
    where = journey.Platform(plan.url, plan.token, plan.fake)
    leg = journey.Leg(plan.run / stage, name, where, http)
    if leg.folder.path.is_dir():  # an attempt cut off before its run block: kept beside
        kept = plan.run / stage / f"{name}.attempt-{int(time.time())}"
        leg.folder.path.rename(kept)
    leg.keep(
        "meta",
        {
            "stage": stage,
            "repeat": name,
            "model": "fake" if plan.fake else "unknown",
            "baton": baton and {k: baton.get(k) for k in ("stage", "workspace_id", "run_id")},
        },
    )
    since = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    started = started_at(plan.container)
    if baton:
        leg.live.project = baton["project"]
    before = await ledger(leg.live)
    made: Json = {}
    try:
        ended = await work(leg, made)
    except legs.Stopped as stopped:
        made["stopped"] = {"step": stopped.step, "why": stopped.why}
        ended = "stopped"
    except TimeoutError:
        ended = "timeout"
    except Exception as error:
        ended = leg.fail(error)
    if stage != "data":
        await legs.leave(leg, stage)
    leg.keep("result", made)
    leg.keep("cost", cost(before, await ledger(leg.live), plan.fake))
    leg.keep("faults", faults(plan.container, since, started))
    leg.close(ended)
    return ended


async def _stage(
    plan: Plan, http: httpx.AsyncClient, stage: str, baton: Json | None, out: Callable[[str], None]
) -> Json | None:
    folder = plan.run / stage
    if (done := read(folder / "baton.json")) is not None:
        out(f"{stage}: đã có gói từ trước, dùng lại")
        return done
    work = legs.LEGS[stage]
    for repeat in range(1, plan.repeats.get(stage, 1) + 1):
        name = str(repeat)
        if (folder / name / "run.json").is_file():
            out(f"{stage} {name}: đã chạy, bỏ qua")
            continue
        if not plan.fake and plan.max_usd is not None and spent(plan.run) >= plan.max_usd:
            write(
                folder / "stop.json", {"why": f"spent {spent(plan.run):.2f} of {plan.max_usd} USD"}
            )
            out(f"{stage} {name}: dừng, đã tiêu {spent(plan.run):.2f} USD")
            return None
        started = time.monotonic()
        ended = await _leg(
            plan, http, stage, name, baton, lambda leg, made: work(leg, baton, plan.ctx, made)
        )
        out(
            f"{stage} {name}: {ended} sau {time.monotonic() - started:.0f}s, "
            f"tổng {spent(plan.run):.2f} USD"
        )
    return await _hand_on(plan, http, stage, baton, out)


def _results(folder: Path) -> list[tuple[str, Json, Json]]:
    """(repeat, run block, result) of each repeat that has a run block, in order."""
    found = []
    for path in sorted(
        folder.glob("*/run.json"), key=lambda p: (len(p.parent.name), p.parent.name)
    ):
        if path.parent.name.isdigit():
            found.append(
                (path.parent.name, read(path) or {}, read(path.parent / "result.json") or {})
            )
    return found


async def _hand_on(
    plan: Plan, http: httpx.AsyncClient, stage: str, baton: Json | None, out: Callable[[str], None]
) -> Json | None:
    """The baton of the stage: the last package of its repeats; for Design the last submitted
    design, locked now; for Execution the first package, the one that opened the seal."""
    folder = plan.run / stage
    made = [(n, r) for n, block, r in _results(folder) if block.get("outcome") == "package"]
    if stage == "execution":
        made = made[:1]
    if not made:
        write(folder / "stop.json", {"why": f"no repeat of {stage} produced a package"})
        out(f"{stage}: không lần nào ra gói, chuỗi dừng ở đây")
        return None
    chosen, result = made[-1]
    if stage == "design":
        lock = read(folder / "lock" / "run.json")
        if lock is None or lock.get("outcome") != "package":
            ended = await _leg(
                plan,
                http,
                stage,
                "lock",
                baton,
                lambda leg, done: legs.lock(leg, baton, result["submitted"], done),
            )
            out(f"design khoá bản của lần {chosen}: {ended}")
        result = read(folder / "lock" / "result.json") or {}
        if "baton" not in result:
            write(folder / "stop.json", {"why": "the project manager's lock did not go through"})
            return None
    handed = {**result["baton"], "from_repeat": chosen}
    write(folder / "baton.json", handed)
    return handed


async def relay(plan: Plan, out: Callable[[str], None] = print) -> Json:
    """The whole chain; where it stopped, None when it reached the end."""
    head = plan.run / "run.json"
    made = {
        "stages": list(plan.stages),
        "repeats": plan.repeats,
        "fake": plan.fake,
        "commit": git("rev-parse", "HEAD"),
        "max_usd": plan.max_usd,
        "model": "fake" if plan.fake else os.environ.get("LOGOS_AGENT_MODEL", "not stated"),
        "prices": {} if plan.fake else meter.prices(),
        "data": plan.ctx.get("data_name"),
        "design_mode": plan.ctx.get("design_mode", "agent"),
    }
    before = read(head)
    write(
        head,
        {
            **made,
            "started": (before or {}).get("started") or datetime.now(UTC).isoformat(),
            "resumed": bool(before),
        },
    )
    parts = urlsplit(plan.url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    baton: Json | None = None
    stopped = None
    async with httpx.AsyncClient(
        base_url=plan.url,
        cookies={api.COOKIE: plan.token},
        headers={"Origin": origin},
        # a read that waits five minutes is a server gone, not a slow answer
        timeout=httpx.Timeout(300, connect=10),
    ) as http:
        for stage in plan.stages:
            baton = await _stage(plan, http, stage, baton, out)
            if baton is None:
                stopped = stage
                break
    write(head, {**read(head), "ended": datetime.now(UTC).isoformat(), "stopped_at": stopped})
    return {"stopped_at": stopped}


def run(plan: Plan, out: Callable[[str], None] = print) -> Json:
    return asyncio.run(relay(plan, out))
