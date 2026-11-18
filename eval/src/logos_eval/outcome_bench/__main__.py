"""The outcome bench.

    python -m logos_eval.outcome_bench family   --out DIR [--count 12]
    python -m logos_eval.outcome_bench run      --out DIR [--count 6] [--execution 2]
                                                [--structures 0,3,7] [--orders none] ...
    python -m logos_eval.outcome_bench score    --out DIR --run FOLDER=TRUTH[=KNOWLEDGE] ...

``family`` writes fresh tables and their truths and prints the truth table; it calls no model.
``run`` spends real model quota: each table is run to the lock, the first ``--execution`` of them
through Execution, and the report is rewritten after each run. ``score`` scores runs saved by any
driver against a truth: a path to a truth file, or the name of one in ``controls/`` (the
hand-written truths of the hand-made planted tables); ``KNOWLEDGE`` labels what the researcher of
that run knew.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from logos_eval.e2e import DEFAULT_EMAIL, DEFAULT_ORIGIN, DEFAULT_URL, Platform, PlatformError
from logos_eval.e2e import sign_in as platform_sign_in
from logos_eval.env import EnvError, load_run_env
from logos_eval.outcome_bench import report, world
from logos_eval.outcome_bench.drive import CHEAP_HYPOTHESIS, TruthGuard, TruthLeak, run_one
from logos_eval.outcome_bench.researcher import Researcher, knowledge_from
from logos_eval.outcome_bench.score import score_run

CONTROLS = Path(__file__).parent / "controls"


def truth_line(truth: dict[str, Any]) -> str:
    e, a = truth["estimand"], truth["adjustment"]
    return (
        f"{truth['table_id']}  {truth['structure']['name']}\n"
        f"    question: {truth['question']['text']}\n"
        f"    {e['kind']} {e['value']:.3f} ({e['source']}); crude {e['crude']:.3f}; "
        f"adjust for {a['required'] or 'nothing'}; keep out {list(a['excluded']) or 'nothing'}; "
        f"rows {truth['population']['column'] or 'all'}"
    )


def cmd_family(args: argparse.Namespace) -> int:
    for structure in world.family(args.count):
        frame, truth = world.build(structure, world.fresh_seed())
        world.write(frame, truth, args.out)
        print(truth_line(truth))
    return 0


def _structures(args: argparse.Namespace) -> list[world.Structure]:
    every = world.family(max(args.count, len(world.CORE)))
    if args.structures:
        return [every[int(i)] for i in args.structures.split(",")]
    return every[: args.count]


def cmd_run(args: argparse.Namespace) -> int:
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    guard = TruthGuard()
    platform = Platform(args.url, args.origin, transport=guard)
    rows: list[dict[str, Any]] = []
    models = {"stage": env.stage.model, "review": env.review.model}
    try:
        platform_sign_in(platform, args.email, args.code)
        before = platform.data("GET", "/admin/engines/hypothesis/settings")["overrides"]
        if not args.full_review:
            platform.set_engine_settings("hypothesis", {**before, **CHEAP_HYPOTHESIS})
        # the design agent chooses the method in the workbench; the other mode repairs a plan
        # code wrote
        design = platform.data("GET", "/admin/engines/experiment_design/settings")["overrides"]
        platform.set_engine_settings("experiment_design", {**design, "mode": "workbench"})
        try:
            for index, structure in enumerate(_structures(args)):
                frame, truth = world.build(structure, world.fresh_seed())
                table, _ = world.write(frame, truth, args.out)
                guard.watch(truth)
                knowledge = knowledge_from(
                    truth, args.orders, origin=args.origin_known, margin_sd=args.margin_sd
                )
                researcher = Researcher.from_truth(truth, knowledge)
                folder = args.out / "runs" / truth["table_id"]
                folder.mkdir(parents=True, exist_ok=True)
                through = index < args.execution
                reached = run_one(
                    platform,
                    env,
                    table,
                    truth,
                    researcher,
                    folder,
                    through_execution=through,
                    limit_seconds=args.hours * 3600,
                    poll_seconds=args.poll,
                )
                print(f"{truth['table_id']} {structure.name}: {reached}")
                row = score_run(folder, truth)
                row["knowledge"] = f"orders {args.orders}"
                row["ended"] = reached
                rows.append(row)
                report.write(rows, args.out, models)
        finally:
            platform.set_engine_settings("hypothesis", before)
            platform.set_engine_settings("experiment_design", design)
    except (PlatformError, TruthLeak) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        if rows:
            report.write(rows, args.out, models)
        return 1
    print(f"report: {args.out / 'report.md'} ({guard.checked} requests checked for the truth)")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    rows = []
    for item in args.run:
        folder, name, *knowledge = item.split("=", 2)
        path = Path(name) if Path(name).suffix == ".json" else CONTROLS / f"{name}.json"
        truth = json.loads(path.read_text(encoding="utf-8"))
        row = score_run(Path(folder), truth, label=Path(folder).name)
        row["knowledge"] = knowledge[0] if knowledge else None
        rows.append(row)
    report.write(rows, args.out)
    print(f"report: {args.out / 'report.md'}")
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="logos_eval.outcome_bench")
    sub = parser.add_subparsers(dest="command", required=True)
    family = sub.add_parser("family", help="write fresh tables and truths; no model")
    family.add_argument("--out", type=Path, required=True)
    family.add_argument("--count", type=int, default=len(world.CORE))
    run = sub.add_parser("run", help="run tables through the Platform with a model")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--count", type=int, default=6, help="structures to run, in family order")
    run.add_argument("--structures", help="indices of the family to run instead, e.g. 0,3,7")
    run.add_argument(
        "--execution", type=int, default=0, help="how many of them go on through Execution"
    )
    run.add_argument(
        "--orders",
        choices=("none", "causes", "after", "all"),
        default="none",
        help="the column orders the researcher knows",
    )
    run.add_argument(
        "--margin-sd", type=float, help="the researcher's margin, in sd; none if unset"
    )
    run.add_argument(
        "--origin-known", action="store_true", help="the researcher knows the data's origin"
    )
    run.add_argument(
        "--full-review", action="store_true", help="keep the deployed literature settings"
    )
    run.add_argument("--hours", type=float, default=2.0, help="wall-clock limit of one run")
    run.add_argument("--poll", type=float, default=10.0)
    run.add_argument("--url", default=DEFAULT_URL)
    run.add_argument("--origin", default=DEFAULT_ORIGIN)
    run.add_argument("--email", default=DEFAULT_EMAIL)
    run.add_argument("--code", help="the sign-in code from the Platform log")
    score = sub.add_parser("score", help="score saved runs against their truths; no model")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="FOLDER=TRUTH[=KNOWLEDGE]",
        help="a saved run folder, its truth (a .json path or a name in controls/), and a label "
        "of what its researcher knew",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return {"family": cmd_family, "run": cmd_run, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
