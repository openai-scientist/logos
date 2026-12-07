"""``python -m logos_eval.s1 fetch|run|report`` (``task bench:s1 -- ...``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from logos_eval.s1.fetch import fetch
from logos_eval.s1.key import CACHE, BenchError, file_problems, load_answers
from logos_eval.s1.run import run, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:s1", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "run", "report"):
        command = commands.add_parser(name)
        if name != "report":
            command.add_argument("--raw", type=Path, default=CACHE / "raw")
        if name != "fetch":
            command.add_argument("--out", type=Path, default=CACHE)
        if name == "run":
            command.add_argument("--system", required=True)
            command.add_argument("--repeats", type=int, default=3, help="runs, for the spread")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            answers, _ = load_answers()
            if file_problems(answers, args.raw):
                fetch(args.raw)
            if problems := file_problems(answers, args.raw):
                raise BenchError("\n".join(["the source changed since the freeze:", *problems]))
            files = sum(len(spec["files"]) for spec in answers["datasets"].values())
            print(f"{files} of {files} files match the key, in {args.raw}")
        elif args.command == "run":
            text, complete = run(args.system, args.raw, args.out, args.repeats)
            print(text)
            return 0 if complete else 1
        else:
            print(write_report(args.out))
    except (BenchError, OSError) as error:  # OSError: a source could not be downloaded
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
