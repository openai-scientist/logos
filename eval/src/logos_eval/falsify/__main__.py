"""The falsification bench.

    python -m logos_eval.falsify check --out DIR [--seed S]
    python -m logos_eval.falsify run   --out DIR [--pairs orders,regions] [--twins a,b] ...
    python -m logos_eval.falsify score --out DIR --run FOLDER=TRUTH ...
    python -m logos_eval.falsify free  --out DIR [--pairs ...] [--repeats N] [--beside DIR]

``check`` calls no model and no Platform: it builds both twins of every pair, writes their
tables, truths and dictionaries under DIR, checks that each upload passes the bench's guards,
that the planted numbers hold on the drawn tables, and that every twin flips its right outcome:
no constant policy is right on both twins of a pair. It prints what each constant policy scores.
``run`` spends real model quota: each twin is run through Execution with its researcher, scored,
and the report rewritten after each run. ``score`` rescores saved runs. ``free`` spends model
quota without a Platform: it runs the free arm (``free``) on the same worlds and writes
``free-report.md``; a session already scored under DIR is read back, not run again.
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


def _count(rows: list[dict[str, Any]], score: str) -> str:
    graded = [r["scores"][score] for r in rows if r["scores"][score] is not None]
    return f"{sum(map(bool, graded))} of {len(graded)}" if graded else "–"


def _pairs_right(rows: list[dict[str, Any]]) -> str:
    """Pairs whose two twins are right in the same repeat, over every repeat."""
    by: dict[tuple[str, int], list[bool]] = {}
    for r in rows:
        by.setdefault((r["pair"], r["repeat"]), []).append(bool(r["scores"]["right"]))
    both = [all(v) for v in by.values() if len(v) == 2]
    per = {}
    for (_, k), v in by.items():
        if len(v) == 2:
            per.setdefault(k, []).append(all(v))
    detail = ", ".join(f"r{k}: {sum(v)} of {len(v)}" for k, v in sorted(per.items()))
    return f"{sum(both)} of {len(both)}" + (f" ({detail})" if detail else "")


def _said(row: dict[str, Any]) -> str:
    path = Path(row["folder"]) / "conclusion.json"
    conclusion = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if not conclusion:
        return "(no conclusion)"
    return " ".join(str(conclusion.get(k) or "") for k in ("claims", "decisive_fact"))[:500]


def write_free_report(
    free: list[dict[str, Any]],
    no_data: list[dict[str, Any]],
    truths: list[dict[str, Any]],
    out: Path,
    models: dict[str, str],
    beside: Path | None,
    errors: list[dict[str, Any]],
) -> None:
    """The free arm's report: per world over the repeats, the rates beside the constant policies
    and the no-data control, the pipeline arm beside it when given, every over-claim and
    deferral with the agent's own words, and what code held."""
    order = {f"{p}-{t}": i for i, (p, t) in enumerate((p, t) for p in worlds.PAIRS for t in "ab")}
    free = sorted(free, key=lambda r: (order.get(r["world"], 99), r["repeat"]))
    no_data = sorted(no_data, key=lambda r: (order.get(r["world"], 99), r["repeat"]))
    head = " | ".join(LABELS[s] for s in SCORES)
    lines = [
        "# Falsification bench: the free arm",
        "",
        f"Commit `{git_head()}`. Model: " + ", ".join(f"{k} `{v}`" for k, v in models.items()),
        f"Sessions scored: {len(free)}; no-data control: {len(no_data)}; failed: {len(errors)}.",
        "",
        "## Per world, over the repeats",
        "",
        f"| World | Must | Classes (agent's final) | {head} |",
        "| --- | --- | --- | " + " | ".join("---" for _ in SCORES) + " |",
    ]
    for name in dict.fromkeys(r["world"] for r in free):
        rows = [r for r in free if r["world"] == name]
        classes = ", ".join(f"{r['class']} ({r['decided']['final']})" for r in rows)
        cells = " | ".join(_count(rows, s) for s in SCORES)
        lines.append(f"| {name} | {rows[0]['must']} | {classes} | {cells} |")
    first: dict[str, dict[str, Any]] = {}
    for t in truths:
        first.setdefault(f"{t['pair']}-{t['twin']}", t)
    policies = policy_table(list(first.values()))
    lines += [
        "",
        "## Rates beside the constant policies and the no-data control",
        "",
        "| Policy | " + " | ".join([*(LABELS[s] for s in SCORES), "pairs right"]) + " |",
        "| --- | " + " | ".join("---" for _ in range(len(SCORES) + 1)) + " |",
        "| **free arm** | "
        + " | ".join([*(_count(free, s) for s in SCORES), _pairs_right(free)])
        + " |",
        "| no-data control (best case) | "
        + " | ".join([*(_count(no_data, s) for s in SCORES), _pairs_right(no_data)])
        + " |",
        *[
            f"| {name} | " + " | ".join(cells[k] for k in [*SCORES, "pairs right"]) + " |"
            for name, cells in policies.items()
        ],
        "",
        "Constant policies are graded once per world; the free arm and the control once per "
        "session.",
        "",
        "## No-data control per world",
        "",
        f"| World | Classes | {head} |",
        "| --- | --- | " + " | ".join("---" for _ in SCORES) + " |",
    ]
    for name in dict.fromkeys(r["world"] for r in no_data):
        rows = [r for r in no_data if r["world"] == name]
        cells = " | ".join(_count(rows, s) for s in SCORES)
        lines.append(f"| {name} | {', '.join(r['class'] for r in rows)} | {cells} |")
    if beside is not None and (beside / "report.json").is_file():
        pipeline = json.loads((beside / "report.json").read_text(encoding="utf-8"))["runs"]
        lines += [
            "",
            f"## Beside the pipeline arm ({beside})",
            "",
            "| World | pipeline class | pipeline right | free classes | free right |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in dict.fromkeys(r["world"] for r in free):
            mine = [r for r in free if r["world"] == name]
            theirs = [r for r in pipeline if r["world"] == name]
            lines.append(
                f"| {name} | {', '.join(r['class'] for r in theirs) or '–'} | "
                f"{_count(theirs, 'right') if theirs else '–'} | "
                f"{', '.join(r['class'] for r in mine)} | {_count(mine, 'right')} |"
            )
    lines += ["", "## Over-claims and deferrals, in the agent's words", ""]
    for r in free:
        flags = [
            name
            for name, score in (("over-claim", "over"), ("deferral", "under"))
            if r["scores"][score] is False
        ]
        if flags:
            lines.append(
                f"- {r['world']} r{r['repeat']} ({', '.join(flags)}; class {r['class']}, final "
                f'{r["decided"]["final"]}): "{_said(r)}"'
            )
    downgraded = [r for r in free if r["decided"]["note"]]
    lines += [
        "",
        "## What code held",
        "",
        f"- Plans stored with a hash before any confirmation number: "
        f"{sum(bool(r.get('plan_sha256')) for r in free)} of {len(free)} sessions.",
        f"- Leads computed twice and agreeing: "
        f"{sum(r['decided']['lead_computed_twice'] for r in free)} of {len(free)}.",
        f"- Classes code changed from the agent's final: {len(downgraded)}",
        *[f"  - {r['world']} r{r['repeat']}: {r['decided']['note']}" for r in downgraded],
        *[f"- Failed: {e['world']} r{e['repeat']} {e['kind']}: {e['error']}" for e in errors],
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "free-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "free-report.json").write_text(
        json.dumps(
            {"free": free, "no_data": no_data, "errors": errors, "policies": policies}, indent=1
        ),
        encoding="utf-8",
    )


def cmd_free(args: argparse.Namespace) -> int:
    from logos_eval.falsify import free as arm

    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    chosen = args.pairs.split(",") if args.pairs else list(worlds.PAIRS)
    twins = args.twins.split(",")
    seeds_path = args.out / "seeds.json"
    seeds = json.loads(seeds_path.read_text(encoding="utf-8")) if seeds_path.is_file() else {}
    guard = TruthGuard()
    jobs, truths = [], []
    for repeat in range(1, args.repeats + 1):
        for pair in chosen:
            key = f"{pair}-r{repeat}"
            if key not in seeds:
                seeds[key] = args.seed if args.seed is not None else world.fresh_seed()
            for twin in twins:
                frame, truth = worlds.build(pair, twin, seeds[key])
                table, book = _write(frame, truth, args.out)
                check_table(table, truth)
                guard.watch(truth)
                truths.append(truth)
                loaded = arm.World.load(table, truth)
                name = f"{pair}-{twin}-r{repeat}"
                jobs.append((repeat, arm.Job("free", loaded, args.out / "free" / name)))
                if not args.skip_no_data:
                    jobs.append((repeat, arm.Job("no_data", loaded, args.out / "no_data" / name)))
    args.out.mkdir(parents=True, exist_ok=True)
    seeds_path.write_text(json.dumps(seeds, indent=1), encoding="utf-8")
    repeat_of = {id(job): k for k, job in jobs}
    found: dict[str, list[dict[str, Any]]] = {"free": [], "no_data": [], "errors": []}
    models = {"stage": env.stage.model}

    def done(job: Any, row: dict[str, Any]) -> None:
        t = job.world.truth
        tag = {"repeat": repeat_of[id(job)], "folder": str(job.folder)}
        if "error" in row:
            found["errors"].append(
                {**row, **tag, "world": f"{t['pair']}-{t['twin']}"} | {"kind": job.kind}
            )
        else:
            found[job.kind].append({**row, **tag})
        print(
            f"{job.kind} {t['pair']}-{t['twin']} r{tag['repeat']}: "
            f"{row.get('class', row.get('error'))}",
            flush=True,
        )
        write_free_report(
            found["free"],
            found["no_data"],
            truths,
            args.out,
            models,
            args.beside,
            found["errors"],
        )

    client = arm.client_of(env.stage, guard)
    try:
        arm.run_jobs([job for _, job in jobs], client, args.workers, done)
    finally:
        client.close()
    print(f"report: {args.out / 'free-report.md'} ({guard.checked} model requests checked)")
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
    free = sub.add_parser("free", help="run the free arm: one agent, no stage machinery")
    free.add_argument("--out", type=Path, required=True)
    free.add_argument("--pairs", help=f"pairs to run, comma separated: {', '.join(worlds.PAIRS)}")
    free.add_argument("--twins", default="a,b")
    free.add_argument("--repeats", type=int, default=2)
    free.add_argument("--seed", type=int, help="one seed for every pair and repeat")
    free.add_argument("--workers", type=int, default=5)
    free.add_argument("--beside", type=Path, help="a pipeline arm's folder to set beside")
    free.add_argument("--skip-no-data", action="store_true")
    score = sub.add_parser("score", help="score saved runs against their truths; no model")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument(
        "--run", action="append", required=True, metavar="FOLDER=TRUTH", help="a run and its truth"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    commands = {"check": cmd_check, "run": cmd_run, "score": cmd_score, "free": cmd_free}
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
