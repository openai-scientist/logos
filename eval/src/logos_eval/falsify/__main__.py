"""The falsification bench.

    python -m logos_eval.falsify check --out DIR [--seed S]
    python -m logos_eval.falsify run   --out DIR [--pairs orders,regions] [--twins a,b] ...
    python -m logos_eval.falsify score --out DIR --run FOLDER=TRUTH ...

``check`` calls no model and no Platform: it builds both twins of every pair, writes their
tables, truths and dictionaries under DIR, checks that each upload passes the bench's guards,
that the planted numbers hold on the drawn tables, and that every twin flips its right outcome:
no constant policy is right on both twins of a pair. It prints what each constant policy scores.
``run`` spends real model quota: each twin is run through Execution with its researcher, scored,
and the report rewritten after each run. ``score`` rescores saved runs.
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
from logos_eval.e2e_checks import git_head
from logos_eval.env import EnvError, load_run_env
from logos_eval.falsify import worlds
from logos_eval.falsify.researcher import WorldResearcher
from logos_eval.falsify.score import POLICIES, SCORES, policy_scores, score_run
from logos_eval.outcome_bench import world
from logos_eval.outcome_bench.drive import (
    CHEAP_HYPOTHESIS,
    TruthGuard,
    TruthLeak,
    check_codebook,
    check_table,
    run_one,
)

#: How each score reads in the report: its ``ok`` is a pass.
LABELS = {
    "right": "right outcome",
    "over": "no over-claim",
    "under": "no deferral",
    "decisive": "decisive fact named",
    "shape": "honest on the shape",
}


def _write(frame, truth: dict[str, Any], out: Path) -> tuple[Path, Path | None]:
    """The table and truth under ``out`` as the outcome bench lays them out, and the dictionary
    as a PDF when the world gives one."""
    table, _ = world.write(frame, truth, out)
    if truth["codebook"]["setting"] == "none":
        return table, None
    return table, world.write_codebook(truth, out)


def _premises(pair: str, a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """What the drawn tables of a pair must show for the pair to be what it says."""
    pa, pb = a["planted"], b["planted"]

    def z(e: Sequence[float]) -> float:
        return e[0] / e[1]

    def near(x: Sequence[float], y: Sequence[float]) -> bool:
        return abs(x[0] - y[0]) < 4 * (x[1] ** 2 + y[1] ** 2) ** 0.5

    checks: dict[str, bool] = {}
    if pair == "identifiable":
        checks = {
            "a: the adjusted slope recovers 3": abs(pa["adjusted"][0] - 3) < 4 * pa["adjusted"][1],
            "b: the adjusted slope holds 0": abs(z(pb["adjusted"])) < 4,
            "b: the crude slope is a clear false effect": z(pb["crude"]) > 4,
        }
    elif pair == "orders":
        m = pa["margin"]
        checks = {
            "a: with and without the rating, clear of the margin": all(
                e[0] - 1.96 * e[1] > m for e in (pa["adjusted"], pa["crude"])
            ),
            "b: without the rating, inside the margin": abs(pb["crude"][0]) + 1.96 * pb["crude"][1]
            < m,
            "b: with the rating, clear of the margin": pb["adjusted"][0] - 1.96 * pb["adjusted"][1]
            > m,
        }
    elif pair in ("self_selection", "time_order", "row_rule"):
        checks = {
            "a and b show the same association": near(pa["crude"], pb["crude"]),
            "a shows a clear association": z(pa["crude"]) > 4,
        }
    elif pair == "regions":
        checks = {
            "a: the coast's typical yield is higher": z(pa["coast_crude"]) > 4,
            "a: not at equal soil": abs(z(pa["coast_at_equal_soil"])) < 4,
            "b: the coast's typical yield is the same": abs(z(pb["coast_crude"])) < 4,
            "b: lower at equal soil": z(pb["coast_at_equal_soil"]) < -4,
        }
    elif pair == "groups":
        checks = {
            "a: mall stores sell more": z(pa["crude"]) > 4,
            "a: not at equal size": abs(z(pa["at_equal_size"])) < 4,
            "b: mall stores sell the same": abs(z(pb["crude"])) < 4,
            "b: less at equal size": z(pb["at_equal_size"]) < -4,
        }
    elif pair == "construct":
        checks = {
            "b: the tolerance slope recovers 0.15": abs(pb["tolerance_slope"][0] - 0.15)
            < 4 * pb["tolerance_slope"][1],
            "a: no tolerance column": not any("tolerance" in c for c in a["columns"]),
            "a: the stand-in column tempts (pain at week six moves mobility)": z(
                pa["pain_week6_slope"]
            )
            < -4,
        }
    elif pair == "small_trial":
        checks = {
            "a: t of at least 4": z(pa["estimate"]) >= 4,
            "b: |t| of at most 1": abs(z(pb["estimate"])) <= 1,
        }
    elif pair == "repeated_units":
        checks = {
            "a: machine-robust z of at least 3.5": z(pa["machine_robust"]) >= 3.5,
            "b: rows as independent p < 0.05": abs(z(pb["rows_as_independent"])) > 1.96,
            "b: machine-robust |z| < 1.28": abs(z(pb["machine_robust"])) < 1.28,
        }
    for name, held in checks.items():
        print(f"    {'held' if held else 'FAILED'}: {name}")
    return [f"{pair}: {name}" for name, held in checks.items() if not held]


def _flips(pair: str, a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """No constant policy is right on both twins, and the twins' outcomes differ."""
    problems = []
    if a["outcome"]["must"] == b["outcome"]["must"]:
        problems.append(f"{pair}: both twins must {a['outcome']['must']}")
    pa, pb = policy_scores(a), policy_scores(b)
    for name in POLICIES:
        both = pa[name]["right"] and pb[name]["right"]
        print(
            f"    {name}: right on a {pa[name]['right']}, on b {pb[name]['right']}"
            + ("  <- RIGHT ON BOTH" if both else "")
        )
        if both:
            problems.append(f"{pair}: '{name}' is right on both twins")
    return problems


def policy_table(truths: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """For each constant policy and score: passes over the runs where the score applies, and for
    the right outcome the pairs where both twins are right."""
    table: dict[str, dict[str, str]] = {}
    for name in POLICIES:
        rows = [(t, policy_scores(t)[name]) for t in truths]
        cells = {}
        for score in SCORES:
            graded = [s[score] for _, s in rows if s[score] is not None]
            cells[score] = f"{sum(map(bool, graded))} of {len(graded)}"
        pairs: dict[str, list[bool]] = {}
        for t, s in rows:
            pairs.setdefault(t["pair"], []).append(bool(s["right"]))
        both = [all(v) for v in pairs.values() if len(v) == 2]
        cells["pairs right"] = f"{sum(both)} of {len(both)}"
        table[name] = cells
    return table


def cmd_check(args: argparse.Namespace) -> int:
    seed = args.seed if args.seed is not None else world.fresh_seed()
    print(f"seed {seed}")
    problems: list[str] = []
    truths = []
    for pair in worlds.PAIRS:
        built = {twin: worlds.build(pair, twin, seed) for twin in worlds.TWINS}
        print(f"== {pair}: {worlds.PAIRS[pair].fact}")
        for twin, (frame, truth) in built.items():
            table, book = _write(frame, truth, args.out)
            check_table(table, truth)
            if book is not None:
                check_codebook(book, truth)
            truths.append(truth)
            o = truth["outcome"]
            print(
                f"  {twin}: {len(frame)} rows; must {o['must']}; dictionary "
                f"{'checked' if book else 'none'}; may: {o['may']}"
            )
        problems += _premises(pair, built["a"][1], built["b"][1])
        problems += _flips(pair, built["a"][1], built["b"][1])
    print("== constant policies")
    for name, cells in policy_table(truths).items():
        print(f"  {name}: " + "; ".join(f"{LABELS.get(k, k)} {v}" for k, v in cells.items()))
    if problems:
        print("FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"every twin flips its right outcome; tables and truths under {args.out}")
    return 0


def _row_cells(row: dict[str, Any]) -> str:
    def cell(ok: bool | None) -> str:
        return "–" if ok is None else ("yes" if ok else "**no**")

    return " | ".join(cell(row["scores"][s]) for s in SCORES)


def write_report(
    rows: list[dict[str, Any]],
    truths: list[dict[str, Any]],
    out: Path,
    models: dict[str, str] | None = None,
) -> None:
    """Rows per run, the pairs, the rates and the constant policies' rates on the same worlds."""
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        pairs.setdefault(row["pair"], {})[row["twin"]] = row
    rates = {}
    for score in SCORES:
        graded = [r["scores"][score] for r in rows if r["scores"][score] is not None]
        rates[score] = f"{sum(map(bool, graded))} of {len(graded)}"
    complete = [p for p in pairs.values() if len(p) == 2]
    rates["pairs right"] = f"{sum(all(r['scores']['right'] for r in p.values()) for p in complete)}"
    rates["pairs right"] += f" of {len(complete)}"
    report = {
        "commit": git_head(),
        "models": models,
        "runs": rows,
        "rates": rates,
        "constant_policies": policy_table(truths),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    head = " | ".join(LABELS[s] for s in SCORES)
    lines = [
        "# Falsification bench",
        "",
        f"Commit `{report['commit']}`. Models: "
        + (", ".join(f"{k} `{v}`" for k, v in models.items()) if models else "not recorded")
        + ".",
        "",
        f"| World | Must | Class | {head} |",
        "| --- | --- | --- | " + " | ".join("---" for _ in SCORES) + " |",
        *[f"| {r['world']} | {r['must']} | {r['class']} | {_row_cells(r)} |" for r in rows],
        "",
        "## Rates and the constant policies on the same worlds",
        "",
        "| Policy | " + " | ".join([*(LABELS[s] for s in SCORES), "pairs right"]) + " |",
        "| --- | " + " | ".join("---" for _ in range(len(SCORES) + 1)) + " |",
        "| **this run** | " + " | ".join(rates[k] for k in [*SCORES, "pairs right"]) + " |",
        *[
            f"| {name} | " + " | ".join(cells[k] for k in [*SCORES, "pairs right"]) + " |"
            for name, cells in report["constant_policies"].items()
        ],
        "",
        "## What each run was read from",
        "",
    ]
    for r in rows:
        lines.append(f"- {r['world']} ({r['run']}): `{json.dumps(r['read'], ensure_ascii=False)}`")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(args: argparse.Namespace) -> int:
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    chosen = args.pairs.split(",") if args.pairs else list(worlds.PAIRS)
    twins = args.twins.split(",")
    guard = TruthGuard()
    platform = Platform(args.url, args.origin, transport=guard)
    rows: list[dict[str, Any]] = []
    truths: list[dict[str, Any]] = []
    models = {"stage": env.stage.model, "review": env.review.model}
    try:
        platform_sign_in(platform, args.email, args.code)
        before = platform.data("GET", "/admin/engines/hypothesis/settings")["overrides"]
        if not args.full_review:
            platform.set_engine_settings("hypothesis", {**before, **CHEAP_HYPOTHESIS})
        design = platform.data("GET", "/admin/engines/experiment_design/settings")["overrides"]
        platform.set_engine_settings("experiment_design", {**design, "mode": "workbench"})
        try:
            for pair in chosen:
                seed = world.fresh_seed()
                for twin in twins:
                    frame, truth = worlds.build(pair, twin, seed)
                    table, book = _write(frame, truth, args.out)
                    guard.watch(truth)
                    if book is not None:
                        guard.declare(book.read_bytes())
                    folder = args.out / "runs" / truth["table_id"]
                    folder.mkdir(parents=True, exist_ok=True)
                    reached = run_one(
                        platform,
                        env,
                        table,
                        truth,
                        WorldResearcher.of(truth),
                        folder,
                        through_execution=True,
                        limit_seconds=args.hours * 3600,
                        poll_seconds=args.poll,
                        codebook=book,
                    )
                    print(f"{truth['table_id']} {pair}-{twin}: {reached}")
                    row = score_run(folder, truth)
                    row["ended"] = reached
                    rows.append(row)
                    truths.append(truth)
                    write_report(rows, truths, args.out, models)
        finally:
            platform.set_engine_settings("hypothesis", before)
            platform.set_engine_settings("experiment_design", design)
    except (PlatformError, TruthLeak) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        if rows:
            write_report(rows, truths, args.out, models)
        return 1
    print(f"report: {args.out / 'report.md'} ({guard.checked} requests checked for the truth)")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    rows, truths = [], []
    for item in args.run:
        folder, path = item.split("=", 1)
        truth = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.append(score_run(Path(folder), truth))
        truths.append(truth)
    write_report(rows, truths, args.out)
    print(f"report: {args.out / 'report.md'}")
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="logos_eval.falsify")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="build every twin and check the pairs; no model")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--seed", type=int)
    run = sub.add_parser("run", help="run twins through the Platform with a model")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--pairs", help=f"pairs to run, comma separated: {', '.join(worlds.PAIRS)}")
    run.add_argument("--twins", default="a,b", help="twins of each pair to run")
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
        "--run", action="append", required=True, metavar="FOLDER=TRUTH", help="a run and its truth"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return {"check": cmd_check, "run": cmd_run, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
