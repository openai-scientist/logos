"""The literature review bench: the stage's screening against SYNERGY's labels.

    python -m logos_eval.review_bench fetch   --review KEY [--pool 300] [--seed S]
    python -m logos_eval.review_bench control --out DIR [--reviews 1] [--pool 300] [--seed S]
    python -m logos_eval.review_bench run     --out DIR [--reviews 6] [--pool 300]
                                              [--depth brief|systematic] [--repeat 2] [--seed S]

``fetch`` downloads one review and prints its question, pool and prevalence; no model. ``control``
screens with stand-ins that include every record and none, at both depths; no model. ``run``
spends real model quota: it reads the stage and review models the way the end-to-end driver does
and screens each pool ``--repeat`` times. Each writes ``report.json`` and ``report.md`` in DIR,
rewritten after each review.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from logos_eval.env import EnvError, load_run_env
from logos_eval.review_bench import score, synergy
from logos_eval.review_bench.screen import (
    Clients,
    model_clients,
    protocol_for,
    screen_pool,
    stand_in_clients,
)

DEPTHS = ("brief", "systematic")


def _commit() -> str:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    head = git("rev-parse", "--short", "HEAD") or "unknown"
    return head + ("+uncommitted" if git("status", "--porcelain") else "")


def _seed(args: argparse.Namespace) -> int:
    return args.seed if args.seed is not None else random.SystemRandom().randrange(1, 10**9)


def _reviews(idx: dict[str, Any], args: argparse.Namespace, seed: int) -> list[str]:
    if args.keys:
        return args.keys.split(",")
    eligible = synergy.eligible(idx, args.pool)
    return sorted(random.Random(seed).sample(eligible, min(args.reviews, len(eligible))))


def cmd_fetch(args: argparse.Namespace) -> int:
    idx = synergy.index()
    seed = _seed(args)
    task = synergy.build_task(idx, args.review, args.pool, seed)
    protocol = protocol_for(task.review)
    blank = sum(1 for r in task.records if not r["abstract"].strip())
    print(f"SYNERGY {idx['version']} ({idx['licence']}), review {task.key}, seed {seed}")
    print(f"question: {protocol.question}")
    print(f"inclusion: {protocol.inclusion[0][:400]}...")
    print(
        f"review: {task.review['records']} records, {task.review['included']} included; "
        f"pool {len(task.pool)} records, {task.included} included "
        f"(prevalence {task.included}/{len(task.pool)}); {len(task.missing)} sampled ids have no "
        f"record; {blank} pool records have no abstract"
    )
    return 0


async def _bench(
    keys: list[str],
    arms: list[tuple[str, str, Clients]],
    repeat: int,
    pool: int,
    seed: int,
    out: Path,
    header: dict[str, Any],
) -> dict[str, Any]:
    idx = synergy.index()
    report: dict[str, Any] = {
        **header,
        "commit": _commit(),
        "scorer_sha256": score.scorer_hash(),
        "dataset": {k: idx[k] for k in ("doi", "version", "released", "licence")},
        "pool": pool,
        "seed": seed,
        "repeat": repeat,
        "reviews": [],
    }
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for key in keys:
        task = synergy.build_task(idx, key, pool, seed)
        labels = dict(task.pool)
        blank = {r["record_id"] for r in task.records if not r["abstract"].strip()}
        row: dict[str, Any] = {
            "task": task.summary(),
            "included_without_abstract": sum(1 for r in blank if labels[r]),
            "arms": {},
        }
        for arm, depth, clients in arms:
            runs = []
            for n in range(1, repeat + 1):
                got = await screen_pool(task, depth, clients, f"{key}:{arm}:{seed}:{n}")
                (out / "runs" / f"{key}-{arm}-{n}.json").write_text(
                    json.dumps(got, indent=1, default=str), encoding="utf-8"
                )
                runs.append(got)
                print(f"{key} {arm} {n}: {score.rates(score.confusion(labels, got['decisions']))}")
            counts: dict[str, int] = {}
            for got in runs:
                counts = score.add(counts, score.confusion(labels, got["decisions"]))
            row["arms"][arm] = {
                "depth": depth,
                **score.rates(counts),
                **score.agreement([got["decisions"] for got in runs]),
                "not_screened": sum(len(got["not_screened"]) for got in runs),
                "third_screener": sum(got["third_screener"] for got in runs),
                "kappa": [got["kappa"] for got in runs],
                **score.per_100(
                    [got["usage"] for got in runs],
                    sum(got["seconds"] for got in runs),
                    len(task.pool) * len(runs),
                ),
                "_runs": [got["decisions"] for got in runs],
            }
        report["reviews"].append(row)
        _write(report, out)
    return report


def _overall(report: dict[str, Any]) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for row in report["reviews"]:
        for arm, got in row["arms"].items():
            total = arms.setdefault(arm, {"counts": {}, "same": [0, 0], "overlap": [0, 0]})
            total["counts"] = score.add(
                total["counts"], {k: got[k] for k in ("tp", "fn", "fp", "tn")}
            )
            for name, key in (("same", "same_decision"), ("overlap", "included_overlap")):
                total[name][0] += got[key]["k"]
                total[name][1] += got[key]["n"]
    return {
        arm: {
            **score.rates(t["counts"]),
            "same_decision": score.wilson(*t["same"]),
            "included_overlap": score.wilson(*t["overlap"]),
        }
        for arm, t in arms.items()
    }


def _rate(r: dict[str, Any]) -> str:
    if r["rate"] is None:
        return f"{r['k']} of {r['n']}"
    return f"{r['k']} of {r['n']} ({r['low']:.2f}–{r['high']:.2f})"


def _write(report: dict[str, Any], out: Path) -> None:
    report["overall"] = _overall(report)
    public = json.loads(json.dumps(report, default=str))
    for row in public["reviews"]:
        for got in row["arms"].values():
            got.pop("_runs", None)
    (out / "report.json").write_text(json.dumps(public, indent=1), encoding="utf-8")
    lines = [
        f"# Review bench: {report['mode']}",
        "",
        f"Commit `{report['commit']}`, scorer `{report['scorer_sha256'][:16]}`, models "
        f"{report['models']}, SYNERGY {report['dataset']['version']} "
        f"({report['dataset']['licence']}), pool {report['pool']}, seed {report['seed']}, "
        f"{report['repeat']} screening(s) per pool. Precision and work saved hold for the pool's "
        "prevalence, not the review's.",
        "",
        "| Review | Arm | Prevalence | Recall | Precision | Work saved | Same decision "
        "| Included overlap | Not screened | Tokens per 100 | Seconds per 100 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["reviews"]:
        for arm, got in row["arms"].items():
            wss = "—" if got["work_saved"] is None else f"{got['work_saved']:.2f}"
            lines.append(
                f"| {row['task']['key']} | {arm} | {_rate(got['prevalence'])} | "
                f"{_rate(got['recall'])} | {_rate(got['precision'])} | {wss} | "
                f"{_rate(got['same_decision'])} | {_rate(got['included_overlap'])} | "
                f"{got['not_screened']} | {got['tokens_per_100']} | {got['seconds_per_100']} |"
            )
    for arm, got in report["overall"].items():
        wss = "—" if got["work_saved"] is None else f"{got['work_saved']:.2f}"
        lines.append(
            f"| **all** | {arm} | {_rate(got['prevalence'])} | {_rate(got['recall'])} | "
            f"{_rate(got['precision'])} | {wss} | {_rate(got['same_decision'])} | "
            f"{_rate(got['included_overlap'])} | | | |"
        )
    lines += ["", "Included records with no abstract in the pool (never includable):"]
    lines += [
        f"- {row['task']['key']}: {row['included_without_abstract']}" for row in report["reviews"]
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_control(args: argparse.Namespace) -> int:
    seed = _seed(args)
    keys = _reviews(synergy.index(), args, seed)
    arms = [
        (f"{name}-{depth}", depth, stand_in_clients(include))
        for name, include in (("include-all", True), ("include-none", False))
        for depth in DEPTHS
    ]
    header = {"mode": "controls (stand-in screeners, no model)", "models": "none"}
    asyncio.run(_bench(keys, arms, 1, args.pool, seed, args.out, header))
    print(f"report: {args.out / 'report.md'}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    seed = _seed(args)
    keys = _reviews(synergy.index(), args, seed)
    arms = [(args.depth, args.depth, model_clients(env.stage, env.review))]
    header = {
        "mode": f"{args.depth} screening with the real models",
        "models": f"stage {env.stage.model}, review {env.review.model}",
    }
    asyncio.run(_bench(keys, arms, args.repeat, args.pool, seed, args.out, header))
    print(f"report: {args.out / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m logos_eval.review_bench")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--review", required=True)
    for p in (fetch, sub.add_parser("control"), sub.add_parser("run")):
        p.add_argument("--pool", type=int, default=300)
        p.add_argument("--seed", type=int, default=None)
        if p is not fetch:
            p.add_argument("--out", type=Path, default=Path(".cache/bench/review/report"))
            p.add_argument("--reviews", type=int, default=1 if p.prog.endswith("control") else 6)
            p.add_argument("--keys", default="", help="comma-separated review keys")
    run = sub.choices["run"]
    run.add_argument("--depth", choices=DEPTHS, default="brief")
    run.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args(argv)
    if getattr(args, "out", None) is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    return {"fetch": cmd_fetch, "control": cmd_control, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
