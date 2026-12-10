"""``python -m logos_eval.trust selftest | score PACKAGE [--truth T] | report PACKAGE... | build
--xlsx FILE | split [--check] | prepare [--quick]`` (``task bench:trust -- ...``); ``report``
takes ``--truth`` once per topic; ``build`` and ``split`` belong to ``topics.py``, ``prepare``
to ``prepare.py``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from logos_eval.trust import broken, decide, topics
from logos_eval.trust import package as fmt
from logos_eval.trust.score import score


def _truths(paths: list[Path]) -> dict[str, dict]:
    truths = {}
    for path in paths:
        truth = fmt.load(path)
        if truth.get("format") != fmt.TRUTH_FORMAT:
            raise ValueError(f"{path} is not {fmt.TRUTH_FORMAT}")
        truths[truth["topic"]] = truth
    return truths


def main(argv: list[str] | None = None) -> int:
    # the reports quote Vietnamese words; a Windows console defaults to cp1252
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["build"], ["split"]):
        return topics.main(argv)
    if argv[:1] == ["prepare"]:
        from logos_eval.trust import prepare  # sklearn and the datasets, only when asked

        return prepare.main(argv[1:])
    parser = argparse.ArgumentParser(prog="bench:trust", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("selftest")
    one = commands.add_parser("score")
    one.add_argument("package", type=Path)
    one.add_argument("--truth", type=Path, action="append", default=[])
    many = commands.add_parser("report")
    many.add_argument("packages", type=Path, nargs="+")
    many.add_argument("--truth", type=Path, action="append", default=[])
    many.add_argument("--look", type=int, default=1)
    many.add_argument("--looks", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "selftest":
        text, complete = broken.selftest()
        print(text)
        return 0 if complete else 1
    try:
        truths = _truths(args.truth)
        if args.command == "score":
            package = fmt.load(args.package)
            print(json.dumps(score(package, truths.get(package.get("topic"))), indent=2))
            return 0
        results = []
        for path in args.packages:
            package = fmt.load(path)
            results.append(score(package, truths.get(package.get("topic"))))
        print(decide.render(decide.summary(results, args.look, args.looks)))
    except (OSError, ValueError) as failed:
        print(f"error: {failed}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
