"""``task bench -- run --suite S --tier small|medium|large (--fake-model | --max-usd X)
[--repeats K] [--jobs N] [--case ID...] [--run NAME]``; ``estimate --suite S --tier T [--from
RUN]``; ``salt --to FILE``; ``register --suite S``; ``report --run NAME [--before NAME]
[--baseline NAME]``; ``rescore --run NAME``.

``run`` needs a running platform. A run goes on when its name is given again. ``register``
freezes a held-out run and is committed before it starts."""

from __future__ import annotations

import argparse
import json
import sys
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
        complete = runner.run(suite(args.suite), options, freeze.check)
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
