"""Run a suite: what may start, how many at once, what it may spend, and going on after a stop.

A run is one folder: ``run.json`` (what was run), ``raw/<case>.<repeat>/`` (what the platform
returned), ``packages/``, ``results/`` (one row per repeat, written as it ends) and ``attempts/``
(the raw and the row of attempts that were run again). The same name goes on with the run. A
repeat that ended in a package, or with none, is never run again; one that crashed is, except in
the held-out tier, where trying again until it works would be choosing the result. ``rescore``
reads the raw folders again with no model."""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_eval.bench import gates
from logos_eval.bench.contract import (
    FINISHED,
    SOMETHING,
    TIERS,
    BenchRefused,
    Case,
    RunContext,
    Suite,
)
from logos_eval.s1.key import ROOT

CACHE = ROOT / ".cache" / "bench" / "runs"


@dataclass(frozen=True)
class Options:
    tier: str
    run: Path
    fake: bool = False
    max_usd: float | None = None
    repeats: int = 1
    jobs: int = 1
    only: tuple[str, ...] = ()


def git(*args: str) -> str:
    command = ["git", "-C", str(ROOT), *args]
    done = subprocess.run(command, capture_output=True, text=True, check=True, encoding="utf-8")
    return done.stdout.strip()


def write(path: Path, value: Any) -> None:
    """Whole or not at all: a run cut off never leaves half a file that reads as a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_suffix(path.suffix + ".part")
    text = json.dumps(value, ensure_ascii=False, indent=1)
    half.write_text(text, encoding="utf-8", newline="\n")
    half.replace(path)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def chosen(suite: Suite, options: Options) -> list[Case]:
    """The cases of the tier, refused before anything is spent."""
    if options.tier not in TIERS:
        raise BenchRefused(f"unknown tier {options.tier!r}; known: {', '.join(TIERS)}")
    if not options.fake and not (options.max_usd and options.max_usd > 0):
        raise BenchRefused("a real model spends money: give --max-usd, or --fake-model")
    if options.repeats < 1 or options.jobs < 1:
        raise BenchRefused("--repeats and --jobs are at least 1")
    cases = suite.cases(options.tier)
    if len({c.id for c in cases}) != len(cases):
        raise BenchRefused("two cases share an id")
    if unknown := sorted(set(options.only) - {c.id for c in cases}):
        raise BenchRefused(f"no case {', '.join(unknown)} in tier {options.tier}")
    cases = [c for c in cases if not options.only or c.id in options.only]
    large = options.tier == "large"
    if other := [c.id for c in cases if c.held_out != large]:
        why = "holds only held-out cases" if large else "never runs a held-out case"
        raise BenchRefused(f"tier {options.tier} {why}: {', '.join(other[:5])}")
    if not cases:
        raise BenchRefused(f"tier {options.tier} has no case")
    return cases


def stamp(suite: Suite, options: Options) -> dict[str, Any]:
    """What every row of the run is tied to."""
    return {
        "suite": suite.name,
        "tier": options.tier,
        "fake": options.fake,
        "commit": git("rev-parse", "HEAD"),
        "uncommitted": bool(git("status", "--porcelain", "--untracked-files=no")),
        "hashes": suite.hashes(options.tier),
        "config": suite.config(options.fake),
    }


def open_run(options: Options, made: dict[str, Any]) -> None:
    """Start the folder, or go on with it when it ran the same thing."""
    path = options.run / "run.json"
    if path.is_file():
        before = read(path)
        for name in ("suite", "tier", "fake", "commit", "hashes", "config"):
            if before[name] != made[name]:
                raise BenchRefused(
                    f"{options.run.name} was run with another {name}: name another --run"
                )
        cases = list(dict.fromkeys([*before["cases"], *made["cases"]]))
        repeats = max(before["repeats"], options.repeats)
        made = {**before, "cases": cases, "repeats": repeats}
    else:
        made = {**made, "started": datetime.now(UTC).isoformat(), "repeats": options.repeats}
    write(path, {**made, "jobs": options.jobs})


def spent(run: Path) -> tuple[float, list[str]]:
    """The money of every attempt, the ones run again included, and those whose money is not
    known."""
    paths = [*run.glob("results/*.json"), *run.glob("attempts/*/row.json")]
    held = {p.parent.name if p.name == "row.json" else p.stem: read(p)["usd"] for p in paths}
    return sum(v for v in held.values() if v is not None), [n for n, v in held.items() if v is None]


def detected(criteria: list[dict[str, Any]]) -> bool:
    """Every criterion the truth requires was met; with none required nothing was detected."""
    asked = [c for c in criteria if c.get("required")]
    return bool(asked) and all(c["status"] == "pass" for c in asked)


def row_of(
    suite: Suite,
    case: Case,
    repeat: int,
    scored: dict[str, Any],
    error: str | None,
    usd: float | None,
) -> dict[str, Any]:
    errors = scored.get("errors") or []
    made = {
        "case": case.id,
        "group": case.group,
        "dataset": case.dataset,
        "stratum": case.stratum,
        "held_out": case.held_out,
        "repeat": repeat,
        "error": error,
        "usd": usd,
        "outcome": scored["outcome"],
        "gates": gates.judge(scored.get("audit") or {}, errors, suite.human_actions),
        "errors": errors,
        "confirmed": scored.get("confirmed") or {},
        "criteria": scored.get("criteria") or [],
        "software": scored.get("software") or {},
        "detail": scored.get("detail") or {},
    }
    if case.group == SOMETHING:
        made["detected"] = detected(made["criteria"])
    return made


def _scored(
    suite: Suite, case: Case, repeat: int, run: Path, error: str | None, ended: str = "crashed"
) -> dict[str, Any]:
    """Project and score one raw folder. ``error`` is how the run failed, ``ended`` its outcome
    then; a failure of the projection or the scorer is kept beside the raw."""
    name = f"{case.id}.{repeat}"
    folder = run / "raw" / name
    usd = suite.spent(folder)
    try:
        package = suite.project(case, folder)
        write(run / "packages" / f"{name}.json", package)
        scored = suite.score(case, package)
    except Exception as failed:
        said = f"not scored, {type(failed).__name__}: {failed}"
        said = f"{error}; {said}" if error else said
        return row_of(suite, case, repeat, {"outcome": ended}, said, usd)
    if error and scored["outcome"] in FINISHED:
        scored = {**scored, "outcome": ended}
    return row_of(suite, case, repeat, scored, error, usd)


def _one(suite: Suite, case: Case, repeat: int, options: Options) -> dict[str, Any]:
    folder, error, ended = options.run / "raw" / f"{case.id}.{repeat}", None, "crashed"
    try:
        suite.run(case, RunContext(folder, repeat, options.fake))
    except Exception as failed:
        error = f"{type(failed).__name__}: {failed}"
        ended = "timeout" if isinstance(failed, TimeoutError) else "crashed"
    return _scored(suite, case, repeat, options.run, error, ended)


def _set_aside(suite: Suite, run: Path, name: str) -> None:
    """Move an attempt that did not finish out of the way; its raw and its money are kept, those
    of one cut off before it wrote a row too."""
    number = len(list(run.glob(f"attempts/{name}.*"))) + 1
    kept = run / "attempts" / f"{name}.{number}"
    kept.mkdir(parents=True)
    if (raw := run / "raw" / name).is_dir():
        shutil.move(raw, kept / "raw")
    if (row := run / "results" / f"{name}.json").is_file():
        shutil.move(row, kept / "row.json")
    else:
        write(kept / "row.json", {"outcome": "interrupted", "usd": suite.spent(kept / "raw")})


def run(
    suite: Suite,
    options: Options,
    registered: Callable[[dict[str, Any]], None] | None = None,
    out: Callable[[str], None] = print,
) -> bool:
    """Whether every repeat of every case finished. ``registered`` refuses a held-out run that
    was not registered as it stands."""
    cases = chosen(suite, options)
    made = stamp(suite, options)
    if options.tier == "large":
        if registered is None:
            raise BenchRefused("the held-out tier needs a registration")
        registered(made)
    open_run(options, {**made, "cases": [c.id for c in cases]})
    work = []
    for repeat in range(1, options.repeats + 1):
        for case in cases:
            name = f"{case.id}.{repeat}"
            path = options.run / "results" / f"{name}.json"
            if path.is_file() and (options.tier == "large" or read(path)["outcome"] in FINISHED):
                out(f"{case.id} {repeat}: already done")
                continue
            if path.is_file() or (options.run / "raw" / name).is_dir():
                _set_aside(suite, options.run, name)
            work.append((case, repeat))
    lock = threading.Lock()

    def one(item: tuple[Case, int]) -> None:
        case, repeat = item
        with lock:
            before, unknown = spent(options.run)
            why = None
            if unknown and not options.fake:
                why = f"the money of {', '.join(unknown)} is not known"
            elif options.max_usd is not None and before >= options.max_usd:
                why = f"{before:.4f} of {options.max_usd} USD spent"
            if why:
                out(f"{case.id} {repeat}: not started, {why}")
                return
        row = _one(suite, case, repeat, options)
        with lock:
            write(options.run / "results" / f"{case.id}.{repeat}.json", row)
            out(f"{case.id} {repeat}: {row['outcome']}, {spent(options.run)[0]:.4f} USD so far")

    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        list(pool.map(one, work))
    asked = [options.run / "results" / f"{c.id}.{r}.json" for c in cases
             for r in range(1, options.repeats + 1)]  # fmt: skip
    return all(p.is_file() and read(p)["outcome"] in FINISHED for p in asked)


def rescore(suite: Suite, run_folder: Path) -> int:
    """Project and score the raw folders again, under the hashes of now; how many rows."""
    head = read(run_folder / "run.json")
    cases = {c.id: c for c in suite.cases(head["tier"])}
    paths = sorted(run_folder.glob("results/*.json"))
    for path in paths:
        old = read(path)
        # what the run itself said stays; what the old scorer could not read is tried again
        error = (old["error"] or "").split("not scored, ")[0].rstrip("; ") or None
        ended = old["outcome"] if error else "crashed"
        write(path, _scored(suite, cases[old["case"]], old["repeat"], run_folder, error, ended))
    # the commit that ran the model stays; the one whose scorer read the raw is named beside it
    write(run_folder / "run.json", {**head, "hashes": suite.hashes(head["tier"]),
                                    "rescored": git("rev-parse", "HEAD") or True})  # fmt: skip
    return len(paths)


def rows_of(run_folder: Path) -> list[dict[str, Any]]:
    return [read(p) for p in sorted(run_folder.glob("results/*.json"))]


def estimate(suite: Suite, tier: str, repeats: int, measured: Path | None) -> dict[str, Any]:
    """Cases times the median cost and time of an earlier real run; nothing is guessed."""
    runs = len(suite.cases(tier)) * repeats
    made: dict[str, Any] = {"suite": suite.name, "tier": tier, "runs": runs}
    made |= {"usd": None, "hours_one_at_a_time": None, "tokens": None}
    if measured is None or read(measured / "run.json")["fake"]:
        return {**made, "note": "not measured: name an earlier real run with --from"}
    soft = [r["software"] for r in rows_of(measured) if r["outcome"] == "package"]
    if not soft:
        return {**made, "note": "not measured: that run finished no package"}

    def total(value: Callable[[dict[str, Any]], float]) -> float:
        return statistics.median(value(s) for s in soft) * runs

    return {
        **made,
        "usd": total(lambda s: s["usd"]),
        "hours_one_at_a_time": total(lambda s: s["wall_s"]) / 3600,
        "tokens": total(lambda s: s["tokens_in"] + s["tokens_out"]),
        "note": f"the median of {len(soft)} packages of {measured.name}",
    }
