"""``python -m logos_eval.s2 run|report`` (``task bench:s2 -- ...``). The key is built once
by ``eval/s2/build_key.py`` and frozen; S1's data is fetched first (``task bench:s1 -- fetch``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from logos_eval.s1.key import BenchError
from logos_eval.s2.key import CACHE
from logos_eval.s2.run import run, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:s2", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, default=CACHE)
        command.add_argument("--system", required=True)
        if name == "run":
            command.add_argument("--repeats", type=int, default=3, help="runs, for the spread")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            text, complete = run(args.system, args.out / args.system, args.repeats)
            print(text)
            return 0 if complete else 1
        print(write_report(args.out / args.system))
    except (BenchError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
