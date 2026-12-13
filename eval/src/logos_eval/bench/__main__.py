"""``task bench -- run --suite S --tier small|medium|large (--fake-model | --max-usd X)
[--repeats K] [--jobs N] [--case ID...] [--run NAME]``; ``estimate --suite S --tier T [--from
RUN]``; ``salt --to FILE``; ``register --suite S``; ``report --run NAME [--before NAME]
[--baseline NAME]``; ``rescore --run NAME``; ``fetch`` (the papers of S2); ``packet --run
NAME... --to DIR`` and ``marks --packet DIR --first CSV --second CSV`` (two people mark S2
blind).

``run`` needs a running platform. A run goes on when its name is given again. ``register``
freezes a held-out run and is committed before it starts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import datetime
from importlib import import_module
from pathlib import Path

from logos_eval.bench import freeze, generated, report, runner
from logos_eval.bench.contract import TIERS, BenchRefused, Suite
from logos_eval.s1.key import ROOT, BenchError

#: name -> (module, function that makes the suite), imported when asked
SUITES = {
    "s1": ("logos_eval.bench.suites.s1", "dsw"),
    "s1-library": ("logos_eval.bench.suites.s1", "library"),
    "s2": ("logos_eval.bench.suites.s2", "hws"),
    "s2-plain": ("logos_eval.bench.suites.s2", "plain"),
    "s2-sheet": ("logos_eval.bench.suites.s2", "sheet"),
    "e2e": ("logos_eval.bench.suites.e2e", "e2e"),
}


def suite(name: str) -> Suite:
    if name not in SUITES:
        raise BenchRefused(f"no suite {name!r}; known: {', '.join(SUITES) or 'none yet'}")
    module, make = SUITES[name]
    return getattr(import_module(module), make)()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--suite", required=True)
    one.add_argument("--tier", choices=TIERS, required=True)
    one.add_argument("--fake-model", action="store_true", help="the scripted model, free")
    one.add_argument("--max-usd", type=float, help="no new case once this much is spent")
    one.add_argument("--repeats", type=int, default=1, help="for stability, never for the sample")
    one.add_argument("--jobs", type=int, default=1, help="cases at once")
    one.add_argument("--case", nargs="+", default=[])
    one.add_argument("--run", help="the name of the run; the same name goes on with it")
    cost = commands.add_parser("estimate")
    cost.add_argument("--suite", required=True)
    cost.add_argument("--tier", choices=TIERS, required=True)
    cost.add_argument("--repeats", type=int, default=1)
    cost.add_argument("--from", dest="measured", help="an earlier real run")
    commands.add_parser("register").add_argument("--suite", required=True)
    shown = commands.add_parser("report")
    shown.add_argument("--run", required=True)
    shown.add_argument("--before", help="an earlier run of this suite to compare with")
    shown.add_argument("--baseline", help="a run of another system on the same cases")
    secret = commands.add_parser("salt", help="once: the seed of the held-out generated tables")
    secret.add_argument("--to", type=Path, required=True, help="a file its keeper holds")
    commands.add_parser("rescore").add_argument("--run", required=True)
    commands.add_parser("fetch", help="the papers of the S2 gold situations")
    blind = commands.add_parser("packet", help="the S2 handoffs of runs, for two people to mark")
    blind.add_argument("--run", nargs="+", required=True)
    blind.add_argument("--to", type=Path, required=True)
    marked = commands.add_parser("marks", help="read the two sheets back into their runs")
    marked.add_argument("--packet", type=Path, required=True)
    marked.add_argument("--first", type=Path, required=True)
    marked.add_argument("--second", type=Path, required=True)
    return parser


def _folder(name: str) -> Path:
    path = runner.CACHE / name
    if not (path / "run.json").is_file():
        raise BenchRefused(f"no run {name} in {runner.CACHE}")
    return path


def _suite_of(folder: Path) -> Suite:
    return suite(runner.read(folder / "run.json")["suite"])


def _publish(folder: Path, *compared: Path | None) -> None:
    made = report.publish(folder, _suite_of(folder), *compared)
    print(f"{made['summary']['decision']['verdict']}\n{folder / 'report.html'}")


@contextmanager
def _scripted() -> Iterator[None]:
    """The scripted model on this machine, as ``bench:bridge`` serves it: refused unless the
    stack's model is that one, so a run meant to be free reaches no model that costs money."""
    from logos_eval.live import __main__ as live
    from logos_eval.live import fake_model
    from logos_eval.s1 import meter

    os.environ.update({name: "0" for name in meter.PRICES.values()})
    live.require_fake_stack()
    with fake_model.serving(1):
        yield


def _do(args: argparse.Namespace) -> int:
    if args.command == "run":
        name = args.run or f"{args.suite}-{args.tier}-{datetime.now():%Y%m%d-%H%M%S}"
        options = runner.Options(
            args.tier,
            runner.CACHE / name,
            args.fake_model,
            args.max_usd,
            args.repeats,
            args.jobs,
            tuple(args.case),
        )
        chosen = suite(args.suite)
        with _scripted() if args.fake_model else nullcontext():
            complete = runner.run(chosen, options, freeze.check)
        _publish(options.run)
        return 0 if complete else 1
    if args.command == "estimate":
        measured = _folder(args.measured) if args.measured else None
        made = runner.estimate(suite(args.suite), args.tier, args.repeats, measured)
        print(json.dumps(made, indent=2))
    elif args.command == "register":
        options = runner.Options("large", runner.CACHE)
        print(freeze.register(runner.stamp(suite(args.suite), options)))
    elif args.command == "report":
        others = (_folder(n) if n else None for n in (args.before, args.baseline))
        _publish(_folder(args.run), *others)
    elif args.command == "salt":
        if args.to.resolve().is_relative_to(ROOT):
            raise BenchRefused("keep the salt outside the repository")
        print(f"sha256 {generated.new_salt(args.to)}\nkeep {args.to}: no other copy exists")
    elif args.command == "fetch":
        from logos_eval.s2 import gold

        gold.fetch(gold.load())
        print(f"the papers are in {gold.PAPERS}")
    elif args.command == "packet":
        from logos_eval.s2 import rubric

        entries = [e for n in args.run for e in _suite_of(_folder(n)).packet(_folder(n))]
        print(rubric.write_packet(entries, args.to), f"handoffs to mark in {args.to / 'packet.md'}")
    elif args.command == "marks":
        from logos_eval.s2 import rubric

        marks, agreement = rubric.read_packet(args.packet, args.first, args.second)
        for name, held in marks.items():
            folder = _folder(name)
            runner.write(folder / "marks.json", {"marks": held, "agreement": agreement})
            print(runner.rescore(_suite_of(folder), folder), "rows of", name, "scored again")
            _publish(folder)
        print(json.dumps(agreement))
    else:
        folder = _folder(args.run)
        print(runner.rescore(_suite_of(folder), folder), "rows scored again")
        _publish(folder)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        return _do(_parser().parse_args(argv))
    except (BenchRefused, BenchError) as refused:
        print(f"error: {refused}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
