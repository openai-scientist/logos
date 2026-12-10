"""``python -m logos_eval.s2 run|report`` (``task bench:s2 -- ...``). The key is built once
by ``eval/s2/build_key.py`` and frozen; S1's data is fetched first (``task bench:s1 -- fetch``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from logos_eval.s1.key import BenchError
from logos_eval.s2.key import CACHE, TIERS
from logos_eval.s2.run import run, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:s2", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, default=CACHE)
        command.add_argument("--system", required=True)
        command.add_argument(
            "--tier",
            choices=sorted(TIERS),
            default="mvp",
            help="mvp: 21 projects on their data; topics: all 60 in words",
        )
        if name == "run":
            command.add_argument("--repeats", type=int, default=3, help="runs, for the spread")
            command.add_argument("--jobs", type=int, default=1, help="cases run at once")
            command.add_argument(
                "--cases", default="", help="comma-separated ids: rerun only these, keep the rest"
            )
    args = parser.parse_args(argv)
    # the MVP tier keeps the folder it always wrote to; another tier writes under its own name
    out = (args.out if args.tier == "mvp" else args.out / args.tier) / args.system
    try:
        if args.command == "run":
            text, complete = run(
                args.system, out, args.repeats, args.tier, args.jobs,
                [c for c in args.cases.split(",") if c.strip()] or None,
            )  # fmt: skip
            print(text)
            return 0 if complete else 1
        print(write_report(out, args.tier))
    except (BenchError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
