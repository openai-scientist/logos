"""The bench from the command line: ``task bench -- <command>``. See ``eval/README.md``.

Only ``run`` can spend money, and it needs a limit in USD."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from logos_eval import (
    batch,
    calibrate,
    drive,
    explain,
    follow,
    ideas,
    ledger,
    plan_faults,
    plant,
    probe,
    quality,
    question_bench,
    replay,
    report,
    score,
    scores,
    tables,
    truth,
)
from logos_eval import topics as topic_key

#: the name of the platform's session cookie (management core/config.py session_cookie_name)
COOKIE = os.environ.get("BENCH_PLATFORM_COOKIE", "platform_session")


def _show(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=1))


def _client() -> httpx.AsyncClient:
    url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
    if not url or not token:
        raise plant.CaseError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN (the session)")
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or url.rstrip("/")
    return httpx.AsyncClient(
        base_url=url.rstrip("/"), cookies={COOKIE: token}, headers={"Origin": origin}, timeout=600
    )


def _counted(
    args: argparse.Namespace, arm: str, cap: float, go: Callable[[Any], dict[str, Any]],
    cell: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """One run counted in its batch's ledger (``--batch``, ``--batch-usd``, ``--batch-hard-usd``):
    its cap held before it starts, its cost at list price written when it ends. Past the target
    it runs and says so; past the hard cap it is refused."""
    given = (args.batch_usd is not None, args.batch_hard_usd is not None)
    if any(given) != bool(args.batch) or (args.batch and not all(given)):
        raise plant.CaseError("give --batch, --batch-usd and --batch-hard-usd together, or none")
    if not args.batch:
        return go(None)
    held = ledger.open_run(args.batch, args.batch_usd, args.batch_hard_usd, cap, arm, args.code,
                           cell)  # fmt: skip
    if held["past_target"]:
        print(f"!!! BATCH {args.batch} PAST ITS TARGET: {held['spent_or_held_before_usd']:.2f} USD "
              f"spent or held, target {args.batch_usd:.2f}, this run's cap {cap:.2f}, "
              f"{held['open_runs']} runs open; it runs on, up to the hard cap "
              f"{args.batch_hard_usd:.2f} !!!", file=sys.stderr, flush=True)  # fmt: skip
    try:
        made = go(held)
    except plant.CaseError:  # refused before it started: it spent nothing
        ledger.close_run(args.batch, held["ticket"], None, 0.0, "refused before it started")
        raise
    ledger.close_run(args.batch, held["ticket"], made["id"], made["usd"])
    return made


def _default_cap(args: argparse.Namespace) -> float:
    """The cap of a LOGOS run: ``--max-usd``, else the one the batch's matrix fixed for it."""
    if args.max_usd is not None:
        return float(args.max_usd)
    first, last = drive.bounds(args.workspace)
    planned = _planned_cap(args.batch, args.code, batch.kind_of({"from": first, "until": last}))
    if planned.get("usd") is None:
        raise plant.CaseError(f"{planned['why']}: give --max-usd")
    print(f"cap {planned['usd']} USD, from {planned['from']}", file=sys.stderr, flush=True)
    return float(planned["usd"])


def _cell(args: argparse.Namespace, kind: str) -> str | None:
    """The registered cell of the batch's matrix this run is for, fixed before it starts; None
    for a run of no batch, or of one with no matrix."""
    from logos_eval import matrix

    path = batch.file_of(args.batch or "")
    held = json.loads(path.read_text(encoding="utf-8")) if args.batch and path.is_file() else {}
    if not matrix.cells(held):
        if args.repetition is not None:
            raise plant.CaseError("--repetition names a cell of a batch's matrix: give a --batch "
                                  "whose file has one")  # fmt: skip
        return None
    try:
        case = plant.read_key(args.code).body["case"]
    except (FileNotFoundError, plant.CaseError, KeyError):
        if args.repetition is None:
            return None  # no key names the case: the run names no cell
        raise
    try:
        return matrix.cell_for(path, case, kind, args.repetition)
    except ValueError as error:
        raise plant.CaseError(str(error)) from error


async def _run(
    args: argparse.Namespace, batch: Any = None, cell: str | None = None
) -> dict[str, Any]:
    first, last = drive.bounds(args.workspace)
    async with _client() as client:
        return await drive.play(
            args.code, client, max_usd=args.max_usd, first=first, last=last, batch=batch,
            cell=cell,
        )  # fmt: skip


def _answer(args: argparse.Namespace) -> None:
    """Show the question that waits on a desk, or answer it."""
    desks = [p for p in (plant.PEOPLE / args.code).iterdir() if (p / "ask").is_dir()]
    if not desks:
        raise plant.CaseError(f"no run was started on the desk {args.code}")
    desk = max(desks, key=lambda p: p.name)
    question = drive.waiting(desk)
    if question is None or args.say is None:
        _show(question or {"waiting": False})
        return
    answer = json.loads(args.say)
    if wrong := drive.problem_of(answer, question):
        raise plant.CaseError(wrong)
    drive.write_json(desk / "answer" / f"{question['n']:03}.json", answer)


def _plain(args: argparse.Namespace) -> int:
    """The plain agent: one desk run and scored, kept runs scored, or all of them listed."""
    from logos_eval import reader
    from logos_eval.plain_agent import cleaning, model, run, sandbox
    from logos_eval.plain_agent import score as plain_score

    if args.plain == "read":
        agent = model.HttpModel(args.model or model.LOGOS_MODEL, model.read_env_file(args.env_file))
        for name in args.run:
            folder = next(f for f in (run.RUNS / name, drive.RUNS / name) if f.is_dir())
            made = reader.read(folder, agent)
            print(name, made["verdict"], made.get("answer"), made.get("problem", ""), made["usd"],
                  flush=True)  # fmt: skip
        return 0
    if args.plain == "report":
        _show(plain_score.gather())
        return 0
    if args.plain == "score":
        for name in args.run:
            made = plain_score.score(run.RUNS / name)
            severe = {k: n for k, n in made["severe"].items() if n}
            print(name, made["verdict"], severe or "no severe error", flush=True)
        return 0
    if args.paired and args.sandbox == "local":
        raise plant.CaseError(
            "A local sandbox can read the whole disk, keys included: run a paired run with "
            "--sandbox docker."
        )
    if args.paired:
        _folder(args.paired)  # the pair runs per plan, however its LOGOS side ended
    wanted = args.model or (run.logos_model(drive.RUNS / args.paired) if args.paired
                            else model.LOGOS_MODEL)  # fmt: skip
    if not wanted:
        raise plant.CaseError(
            f"the paired run {args.paired} names no model of the assistant: give --model"
        )
    # the cap comes from the matrix, fixed for this kind of run before either side ran,
    # never from the paired run's own cost
    cell = _cell(args, run.kind(args.start))
    planned = _planned_cap(args.batch, args.code, run.kind(args.start))
    cap_from: Any = {"given": "--max-usd"} if args.max_usd is not None else planned
    if args.max_usd is None and planned.get("usd") is None:
        raise plant.CaseError(f"{planned['why']}: give --max-usd")
    usd = args.max_usd if args.max_usd is not None else planned["usd"]
    try:
        if args.fake:
            agent: Any = model.ProtocolFake(model=wanted)
        else:
            agent = model.HttpModel(wanted, model.read_env_file(args.env_file))
        box = sandbox.DockerSandbox() if args.sandbox == "docker" else sandbox.LocalSandbox()
    except (model.ModelError, RuntimeError) as error:
        raise plant.CaseError(str(error)) from error
    caps = run.Caps(usd=usd, turns=args.max_turns, tokens=args.max_tokens)
    made = _counted(args, run.KIND, usd, lambda batch: asyncio.run(
        run.play(args.code, agent, box, caps, paired=args.paired, batch=batch, cap_from=cap_from,
                 start=args.start, cell=cell)
    ), cell)  # fmt: skip
    if args.start in ("natural", "bare"):  # no claims: its report is read (``reader``)
        _show({"run": str(run.RUNS / made["id"]), "ended": made["ended"], "why": made["why"],
               "trace": made["trace"], "measured": made["measured"]})  # fmt: skip
        return 0
    scored = plain_score.score(run.RUNS / made["id"])
    _show({"run": str(run.RUNS / made["id"]), "ended": made["ended"], "why": made["why"],
           "trace": made["trace"], "measured": made["measured"], "seal": made["seal"],
           "verdict": scored["verdict"],
           "cleaning": cleaning.score(run.RUNS / made["id"]) if args.start == "file" else None,
           "severe": {k: n for k, n in scored["severe"].items() if n}})  # fmt: skip
    return 0


def _study(args: argparse.Namespace) -> None:
    """Kept runs of any arm scored as whole studies, then a batch's counted."""
    from logos_eval import study
    from logos_eval.plain_agent import run, sandbox

    if args.recover and len(args.run) != 1:
        raise plant.CaseError("--recover reads the script of one run: name that run alone")
    box = sandbox.LocalSandbox if args.sandbox == "local" else sandbox.DockerSandbox
    truth.code_sandbox = box
    for name in args.run:
        folder = next((f for f in (drive.RUNS / name, run.RUNS / name)
                       if (f / "run.json").is_file()), None)  # fmt: skip
        if folder is None:
            raise plant.CaseError(f"no kept run {name}")
        made = study.score(folder, box(), args.recover)
        print(name, made["arm"], made["case"], "passed" if made["passed"] else
              "open" if made["passed"] is None else "not passed", flush=True)  # fmt: skip
        for condition, held in made["conditions"].items():
            print(f"  {condition}: {held['state']} {held['why']}".rstrip())
    if args.freeze and not args.batch:
        raise plant.CaseError("--freeze fixes the results of a --batch")
    if args.freeze:
        print(study.freeze(args.batch, args.freeze))
    if args.batch:
        _show(study.over(args.batch))


def _planned_cap(name: str | None, code: str, kind: str) -> dict[str, Any]:
    """The cap the batch's matrix fixed for a run of this kind on the desk's case."""
    from logos_eval import matrix

    if not name:
        return {"usd": None, "why": "no --batch, so no matrix to read the cap from"}
    try:
        case = plant.read_key(code).body["case"]
    except (FileNotFoundError, plant.CaseError, KeyError):
        return {"usd": None, "why": f"no key for the desk {code}"}
    return matrix.cap_for(batch.file_of(name), case, kind)


def _folder(run: str) -> Path:
    folder = drive.RUNS / run
    if not (folder / "run.json").is_file():
        raise plant.CaseError(f"no kept run {run}")
    return folder


def _batch_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch", help="the batch whose ledger counts this run")
    parser.add_argument(
        "--batch-usd",
        type=float,
        help="the batch's target at list price: a run past it still runs, and is told loudly",
    )
    parser.add_argument(
        "--batch-hard-usd",
        type=float,
        help="the batch's hard cap at list price: a run that could take it past is refused",
    )
    parser.add_argument(
        "--repetition",
        type=int,
        help="the repetition of the batch's matrix this run is for, kept in run.json as its "
        "cell; needed where the matrix plans more than one, and the same one for a run done again",
    )


def _workspaces(names: list[str]) -> None:
    """Print what each Workspace is for and how many of the runs named did it, check by check."""
    graded, unread, meant, reached = [], [], {}, {}
    order = list(quality.PURPOSE)
    for name in names:
        folder = _folder(name)
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        first, last = run.get("from") or "data", run.get("until") or run.get("from") or "data"
        for space in order[order.index(first) : order.index(last) + 1]:
            meant[space] = meant.get(space, 0) + 1
            reached[space] = reached.get(space, 0) + bool((run.get("used") or {}).get(space))
        scored = scores.latest(folder)
        rows = batch.grade(folder, run, scored, batch._events(folder)) if scored else []
        (graded.extend(rows) if rows else unread.append(name))
    for space, checks in quality.by_workspace(graded).items():
        print(f"\n{space}: {quality.PURPOSE[space]}")
        print(f"  {reached.get(space, 0)} of {meant.get(space, 0)} runs meant to use it did; "
              "the counts below are of those that got that far")  # fmt: skip
        for check, n in checks.items():
            asked = n[quality.MEETS] + n[quality.MISSES]
            print(f"  {n[quality.MEETS]:>3} of {asked:<3} {check} "
                  f"({n[quality.NOT_SCORED]} not scored)")  # fmt: skip
    if unread:
        print(f"\nnot scored yet, so left out: {', '.join(unread)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the public tables")
    build = commands.add_parser("build", help="build a case: its desk and its key")
    build.add_argument("case", choices=plant.cases())
    build.add_argument("--seed", type=int, default=1)
    build.add_argument("--shape", choices=plant.SHAPES, default="csv", help="how the file is sent")
    verify = commands.add_parser("verify", help="prove by simulation that cases ask what they say")
    verify.add_argument("case", nargs="*", default=[])
    verify.add_argument("--seed", type=int, default=1)
    run = commands.add_parser("run", help="run a desk on the platform; calls models, costs money")
    run.add_argument("code")
    run.add_argument(
        "--max-usd",
        type=float,
        help="when not given, the cap the batch's matrix fixed for this kind of run on the case "
        "(--batch)",
    )
    run.add_argument(
        "--workspace",
        choices=drive.WORKSPACES,
        help="none: Data to Execution, end to end. data, question or design: that Workspace "
        "alone (design stops at Design). execution: Design then Execution from the standard "
        "input; this is the run Design -> Execution",
    )
    _batch_options(run)
    answer = commands.add_parser("answer", help="the question waiting on a desk, or its answer")
    answer.add_argument("code")
    answer.add_argument("say", nargs="?", help='JSON: {"do": ..., "from": ..., "reason": ...}')
    scored = commands.add_parser("score", help="score kept runs by code")
    scored.add_argument("run", nargs="*", default=[], help="every kept run when none is named")
    spaces = commands.add_parser(
        "workspaces", help="each Workspace against what it is for, over scored runs; free"
    )
    spaces.add_argument("run", nargs="*", default=[], help="every scored run when none is named")
    commands.add_parser(
        "plan-faults", help="faults planted in right plans, and how many Design's code tells; free"
    )
    commands.add_parser(
        "replay", help="faults planted in a study's number, and how many lower its claim; free"
    )
    calibrated = commands.add_parser(
        "calibrate", help="how often the platform's statistics conclude something false; free"
    )
    calibrated.add_argument("cell", nargs="*", default=[], help="every cell when none is named")
    calibrated.add_argument("--draws", type=int, help="studies in each cell")
    calibrated.add_argument("--again", action="store_true", help="read the kept studies again")
    calibrated.add_argument(
        "--workers",
        type=int,
        default=calibrate.WORKERS,
        help="processes at once; fewer when the machine is busy",
    )
    probed = commands.add_parser("probe", help="the platform's code on every table and size; free")
    probed.add_argument("what", choices=["tables", "sizes"])
    probed.add_argument("name", nargs="*", default=[], help="tables, or numbers of rows")
    compared = commands.add_parser("compare", help="two versions of the platform, case by case")
    compared.add_argument("before", help="the commit, or its start, of the runs before")
    compared.add_argument("after", help="the commit, or its start, of the runs after")
    widened = commands.add_parser(
        "ideas", help="how far kept runs widened the person's ideas, counted by code; free"
    )
    widened.add_argument("run", nargs="+")
    keyed = commands.add_parser("topics", help="the topics' key counted again; free")
    keyed.add_argument("topic", nargs="*", default=[], help="every topic when none is named")
    explained = commands.add_parser(
        "explain", help="a task for Claude to judge a run's explanations, or its verdict read"
    )
    explained.add_argument("run")
    explained.add_argument("--read", action="store_true", help="read the verdict written")
    reported = commands.add_parser(
        "report", help="all the runs in one table; with a batch, its tables for the team"
    )
    reported.add_argument("batch", nargs="?", help="a batch in eval/batches/<name>.json")
    reported.add_argument(
        "--to", help="the report's folder under .cache/bench/reports (default: the batch's name)"
    )
    reported.add_argument(
        "--batch-file",
        type=Path,
        help="an archived copy of the batch file, read in place of eval/batches/<name>.json",
    )
    reported.add_argument(
        "--against",
        type=Path,
        help="another report folder of the batch (made from an archive copy) to compare with",
    )
    reported.add_argument(
        "--previous",
        type=Path,
        help="the previous report folder of the batch: each run's verdict that changed, and why",
    )
    reported.add_argument(
        "--bundle",
        nargs="?",
        const="",
        help="also write evaluation-report-bundle/, by default in the report's folder",
    )
    cited = commands.add_parser(
        "citations", help="check a run's citations at Crossref and DataCite; free, online"
    )
    cited.add_argument("run")
    whole = commands.add_parser(
        "study", help="score kept runs of any arm as whole studies, or count a batch's; free"
    )
    whole.add_argument("run", nargs="*", default=[], help="kept runs, of the platform or an agent")
    whole.add_argument("--batch", help="the studies of this batch that passed, by case and arm")
    whole.add_argument(
        "--freeze",
        metavar="SCORER",
        help="fix the results of --batch as this scorer version gave them: no later score or "
        "reading changes them",
    )
    whole.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    whole.add_argument(
        "--recover",
        metavar="SCRIPT:FRAME:GROUP:OUTCOME:A:B",
        help="for one run kept before the hand-in was asked: its script and the table in it",
    )
    proved = commands.add_parser(
        "prove", help="over many builds, which careless readings a newcomer case flips; free"
    )
    proved.add_argument("case", nargs="+", choices=plant.cases())
    proved.add_argument("--builds", type=int, default=20)
    commands.add_parser("selftest", help="every broken package must fail its scorer; free")
    floored = commands.add_parser(
        "floor", help="a library's floor on planted tables and clean twins; free"
    )
    floored.add_argument("table", nargs="+", help="a public table, or a case with a clean twin")
    floored.add_argument("--seed", type=int, default=1, help="the seed of a case")
    floored.add_argument("--library", choices=("ydata", "deepchecks", "pyod"), default="ydata")
    harder = commands.add_parser(
        "harder", help="what a tool catches of six faults at three levels, and its alarms; free"
    )
    harder.add_argument("table", nargs="*", help="development tables (default: every one)")
    harder.add_argument("--small", action="store_true", help="a fixed few tables, about a minute")
    harder.add_argument("--tool", default="logos",
                        choices=("logos", "simple", "ydata", "deepchecks", "pyod"))  # fmt: skip
    harder.add_argument("--workers", type=int, default=2)
    plain = commands.add_parser(
        "plain-agent", help="the plain agent on one desk (run), its score, or all its runs"
    )
    plain_do = plain.add_subparsers(dest="plain", required=True)
    plain_run = plain_do.add_parser("run", help="run one desk; a real model costs money")
    plain_run.add_argument("code")
    plain_run.add_argument(
        "--max-usd",
        type=float,
        help="the only cap by default; when not given, the cap the batch's matrix fixed "
        "for a plain agent's run on the case (--batch), priced without the cache",
    )
    plain_run.add_argument(
        "--max-turns", type=int, help="model calls; none by default, as LOGOS has none"
    )
    plain_run.add_argument(
        "--max-tokens", type=int, help="input and output; none by default, as LOGOS has none"
    )
    _batch_options(plain_run)
    plain_run.add_argument("--paired", help="the LOGOS run on the same desk: its model is used")
    plain_run.add_argument("--model", help="the model, when no paired run names it")
    plain_run.add_argument(
        "--env-file",
        type=Path,
        default=tables.ROOT / ".env.live",
        help="LOGOS_AGENT_BASE_URL and LOGOS_AGENT_API_KEY, read at run time",
    )
    plain_run.add_argument(
        "--start",
        choices=["design", "file", "natural", "bare"],
        default="design",
        help="design: handed what LOGOS's Design is handed; file: the brief, the document and the "
        "table only, errors included; natural: the same files and no method taught; "
        "bare: the model alone, one reply, no tool",
    )
    plain_run.add_argument("--fake", action="store_true", help="a scripted model: costs nothing")
    plain_run.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    plain_score = plain_do.add_parser("score", help="score plain-agent runs by code")
    plain_score.add_argument("run", nargs="+")
    plain_read = plain_do.add_parser(
        "read", help="read which answer the report of each run gives, of any arm"
    )
    plain_read.add_argument("run", nargs="+")
    plain_read.add_argument("--model")
    plain_read.add_argument("--env-file", type=Path, required=True)
    plain_do.add_parser("report", help="every plain-agent run and its verdict")
    audited = commands.add_parser(
        "audit-inputs", help="the intake checks on every table, topic and case; free"
    )
    audited.add_argument("--verify", action="store_true", help="also prove every case (slow)")
    audited.add_argument("--write", type=Path, help="append the result to this Markdown file")
    followed = commands.add_parser("trace", help="follow a number or claim of a run back")
    followed.add_argument("run")
    followed.add_argument("needle", help="an event id, a key of score.json, or a number")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    try:
        if args.command == "fetch":
            problems = tables.fetch()
            _show({"problems": problems})
            return bool(problems)
        if args.command == "build":
            made = plant.make(args.case, args.seed)
            proof = truth.verify(made)  # a case that does not ask what it says is never built
            if not proof["ok"]:
                _show({"refused": "the case does not prove itself", "proof": proof})
                return 1
            _show({"desk": str(plant.DESK / plant.write(made, shape=args.shape)), "proof": proof})
        elif args.command == "verify":
            proofs = [truth.verify(plant.make(c, args.seed)) for c in args.case or plant.cases()]
            _show(proofs)
            return not all(p["ok"] for p in proofs)
        elif args.command == "run":
            first, last = drive.bounds(args.workspace)
            cell = _cell(args, batch.kind_of({"from": first, "until": last}))
            args.max_usd = _default_cap(args)
            _show(_counted(args, "logos", args.max_usd,
                           lambda batch: asyncio.run(_run(args, batch, cell)), cell))  # fmt: skip
        elif args.command == "answer":
            _answer(args)
        elif args.command == "score":
            names = args.run or sorted(p.parent.name for p in drive.RUNS.glob("*/run.json"))
            for name in names:
                made = score.score(_folder(name))
                severe = {k: n for k, n in made["severe"].items() if n}
                print(name, made["verdict"], severe or "no severe error", flush=True)
        elif args.command == "workspaces":
            _workspaces(args.run or sorted(p.parent.name for p in drive.RUNS.glob("*/run.json")))
        elif args.command == "plan-faults":
            found = plan_faults.measure()
            for kind, n in found["faults"].items():
                print(f"{n['caught']:>3} of {n['planted']:<3} {kind}", *n["let_through"], sep="; ")
            print(f"{len(found['false_alarms'])} of {found['whole']} right plans told of a fault")
        elif args.command == "replay":
            found = replay.measure()
            for told, rows in found.items():
                print(f"{told}: {sum(r['caught'] for r in rows)} of {len(rows)} brought down")
            missed = Counter(f"{r['fault']} ({r['in']})" for r in found["faults"]
                             if not r["caught"])  # fmt: skip
            print("not caught:", dict(missed))
        elif args.command == "calibrate":
            if unknown := sorted(set(args.cell) - set(calibrate.CELLS)):
                raise plant.CaseError(f"no cell {unknown}: {', '.join(calibrate.CELLS)}")
            names = args.cell or list(calibrate.CELLS)
            lines = (calibrate.again(names) if args.again
                     else calibrate.run(names, args.draws, args.workers))  # fmt: skip
            for line in lines:
                wrong = line["studies_with_a_false_conclusion"]
                said = line["findings"] or "as promised"
                print(line["cell"], f"false {wrong['count']} of {wrong['of']}", said, line["broke"],
                      flush=True)  # fmt: skip
        elif args.command == "probe":
            lines = (probe.run_tables(args.name or None) if args.what == "tables"
                     else probe.run_sizes([int(n) for n in args.name] or None))  # fmt: skip
            for line in lines:
                print(json.dumps(line, ensure_ascii=False), flush=True)
        elif args.command == "compare":
            _show(report.compare(report.gather(drive.RUNS), args.before, args.after))
        elif args.command == "ideas":
            print(ideas.text_of([(run, ideas.of_run(_folder(run))) for run in args.run]))
        elif args.command == "topics":
            lines = topic_key.check(args.topic or None)
            for line in lines:
                print(json.dumps(line, ensure_ascii=False), flush=True)
            counted = [x for x in lines if x["by"] == "code"]
            wrong = [x for x in counted if not x["same"]]
            print(f"{len(counted) - len(wrong)} of {len(counted)} items counted by code are the "
                  f"key's; {len(lines) - len(counted)} are judged by reading")  # fmt: skip
            return bool(wrong)
        elif args.command == "explain":
            folder = _folder(args.run)
            if args.read:
                _show(explain.read(folder))
            else:
                made = explain.task(folder)
                print(f"{len(made['texts'])} texts to judge: {folder / 'judge'}")
        elif args.command == "report":
            if args.batch:
                folder = batch.write(
                    args.batch,
                    args.to,
                    args.bundle,
                    args.batch_file,
                    args.against,
                    args.previous,
                )
                print(folder / "report.md")
            else:
                print(report.text_of(report.gather(drive.RUNS)))
        elif args.command == "citations":
            folder = _folder(args.run)
            products = json.loads((folder / "products.json").read_text(encoding="utf-8"))
            handoff = (products.get("question") or {}).get("handoff")
            found = question_bench.check_citations(handoff)
            (folder / "citations.json").write_text(
                json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            _show({k: found[k] for k in ("real", "fabricated", "unchecked")})
        elif args.command == "study":
            _study(args)
        elif args.command == "prove":
            from logos_eval import traps

            for case in args.case:
                _show(traps.whole(case, range(1, args.builds + 1)))
        elif args.command == "selftest":
            from logos_eval.question_bench import broken

            found = broken.selftest()
            _show({"question": {"broken": len(found["results"]), "missed": found["missed"]}})
            return bool(found["missed"])
        elif args.command == "floor":
            from logos_eval.data_bench import run as floor

            cases = [t for t in args.table if (plant.CASES / f"{t}.toml").is_file()]
            lines = floor.run_floor([t for t in args.table if t not in cases],
                                    library=args.library)  # fmt: skip
            lines += [floor.case_floor(c, args.seed, library=args.library) for c in cases]
            for line in lines:
                print(json.dumps({k: v for k, v in line.items() if k != "alerts"},
                                 ensure_ascii=False), flush=True)  # fmt: skip
        elif args.command == "harder":
            from logos_eval.data_bench import harder, planted

            names = args.table or (harder.SMALL if args.small else planted.public_tables())
            lines = []
            for line in harder.run(names, args.tool, args.workers):
                lines.append(line)
                print(json.dumps(line, ensure_ascii=False, default=str), flush=True)
            _show(harder.summary(lines))
        elif args.command == "plain-agent":
            return _plain(args)
        elif args.command == "audit-inputs":
            from logos_eval import audit

            made = audit.run(verify=args.verify)
            out = drive.RUNS.parent / "audit"
            out.mkdir(parents=True, exist_ok=True)
            (out / "inputs.json").write_text(
                json.dumps(made, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            if args.write:
                with args.write.open("a", encoding="utf-8") as f:
                    f.write("\n" + audit.markdown(made))
            _show(made["counts"])
        elif args.command == "trace":
            _show(follow.follow(_folder(args.run), args.needle))
    except plant.CaseError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
