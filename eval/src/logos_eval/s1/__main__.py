"""``python -m logos_eval.s1 fetch|run|report|kappa`` (``task bench:s1 -- ...``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from logos_eval.s1 import planted
from logos_eval.s1.fetch import fetch, fetch_p60
from logos_eval.s1.key import (
    CACHE,
    P60_ANSWERS,
    P60_DIR,
    BenchError,
    file_problems,
    load_answers,
)
from logos_eval.s1.run import TIERS, kappa, run, write_blind, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:s1", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--tier", choices=TIERS, default="mvp")
        if name != "report":
            command.add_argument("--raw", type=Path, default=CACHE / "raw")
        if name != "fetch":
            command.add_argument("--out", type=Path, help="default: a folder per tier")
        if name == "run":
            command.add_argument("--system", required=True)
            command.add_argument("--repeats", type=int, default=3, help="runs, for the spread")
        if name == "report":
            command.add_argument(
                "--blind", action="store_true", help="write the sheet to grade explanations"
            )
    graded = commands.add_parser("kappa", help="agreement of two filled grading sheets")
    graded.add_argument("scores", type=Path, nargs=2)
    args = parser.parse_args(argv)
    if args.command in ("run", "report") and args.out is None:  # a report never mixes two tiers
        args.out = CACHE if args.tier == "mvp" else CACHE / args.tier
    try:
        if args.command == "fetch" and args.tier == "planted":
            datasets, _ = planted.write(args.raw)
            print(f"{len(datasets)} planted tables match the key, in {args.raw}")
        elif args.command == "fetch":
            p60 = args.tier == "p60"
            answers, _ = load_answers(P60_DIR, P60_ANSWERS) if p60 else load_answers()
            if file_problems(answers, args.raw):
                (fetch_p60 if p60 else fetch)(args.raw)
            if problems := file_problems(answers, args.raw):
                raise BenchError("\n".join(["the source changed since the freeze:", *problems]))
            files = len({f for spec in answers["datasets"].values() for f in spec["files"]})
            print(f"{files} of {files} files match the key, in {args.raw}")
        elif args.command == "run":
            text, complete = run(args.system, args.raw, args.out, args.repeats, args.tier)
            print(text)
            return 0 if complete else 1
        elif args.command == "kappa":
            print(kappa(*args.scores))
        elif args.blind:
            print(write_blind(args.out))
        else:
            print(write_report(args.out))
    except (BenchError, OSError) as error:  # OSError: a source could not be downloaded
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
