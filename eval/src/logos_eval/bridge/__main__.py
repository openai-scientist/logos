"""``task bench:bridge -- run --tier p60|planted|mvp [--topic ID...] [--repeats K]
[--transform rows|columns] (--fake-model | --max-usd X) [--round confirm] [--run NAME] [--again]``,
``-- project RAW_DIR`` and ``-- truth --tier T``.

``run`` needs a running stack, ``BENCH_PLATFORM_URL`` and ``BENCH_PLATFORM_TOKEN``, and for a real
model the prices ``BENCH_USD_PER_MTOK_INPUT`` and ``_OUTPUT``. ``project`` reads the raw folder of
one topic, or a folder of them, with no network."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from logos_eval.bridge import drive, keys, transform
from logos_eval.bridge.project import project
from logos_eval.s1 import key, meter
from logos_eval.s1.key import BenchError
from logos_eval.trust.package import ROUNDS
from logos_eval.trust.score import score

CACHE = key.CACHE.parent / "bridge"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench:bridge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--tier", choices=keys.TIERS, required=True)
    one.add_argument("--topic", nargs="+", default=[])
    one.add_argument("--repeats", type=int, default=1)
    one.add_argument("--transform", choices=transform.KINDS)
    one.add_argument("--fake-model", action="store_true", help="the scripted model, free")
    one.add_argument("--max-usd", type=float, help="no new topic once this much is spent")
    one.add_argument("--round", choices=ROUNDS, default=drive.DEVELOPMENT)
    one.add_argument("--run", help="the name of the run; the same name goes on with it")
    one.add_argument("--again", action="store_true", help="run the finished topics again too")
    one.add_argument("--raw", type=Path, default=key.CACHE / "raw")
    read = commands.add_parser("project")
    read.add_argument("raw_dir", type=Path)
    many = commands.add_parser("truth")
    many.add_argument("--tier", choices=keys.TIERS, required=True)
    return parser


def _run(args: argparse.Namespace) -> int:
    # everything that can be refused is refused before a call leaves this machine
    topics = drive.chosen(args.tier, args.topic, args.round)
    drive.require_limit(args.fake_model, args.max_usd)
    from logos_eval.live import __main__ as live_main
    from logos_eval.live import fake_model

    if args.fake_model:
        os.environ.update({name: "0" for name in meter.PRICES.values()})
        live_main.require_fake_stack()
    meter.prices()
    url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
    if not url or not token:
        raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    folder = CACHE / (args.run or datetime.now().strftime("%Y%m%d-%H%M%S"))
    options = drive.Options(
        folder, args.raw, args.repeats, args.transform, args.fake_model, args.max_usd,
        args.round, args.again,
    )  # fmt: skip
    print(f"run: {folder}", flush=True)
    with fake_model.serving(1) if args.fake_model else nullcontext():
        return drive.run(topics, options, url.rstrip("/"), token)


def _project(args: argparse.Namespace) -> int:
    folders = [args.raw_dir]
    if not (args.raw_dir / "meta.json").is_file():
        folders = sorted(p.parent for p in args.raw_dir.glob("*/meta.json"))
    if not folders:
        raise ValueError(f"{args.raw_dir} holds no raw folder")
    for folder in folders:
        package = project(folder)
        tier = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["tier"]
        truth = keys.truth(keys.topics(tier)[package["topic"]])
        made = {"package": package, "score": score(package, truth)}
        print(json.dumps(made, ensure_ascii=False, indent=2))
    return 0


def _truth(args: argparse.Namespace) -> int:
    folder = CACHE / "truth"
    folder.mkdir(parents=True, exist_ok=True)
    topics = keys.topics(args.tier)
    for name, topic in topics.items():
        text = json.dumps(keys.truth(topic), indent=1)
        (folder / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(topics)} truths in {folder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        return {"run": _run, "project": _project, "truth": _truth}[args.command](args)
    except (OSError, ValueError, RuntimeError, BenchError) as failed:
        print(f"error: {failed}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
