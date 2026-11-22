"""The falsification bench.

    python -m logos_eval.falsify check   --out DIR [--seed S]
    python -m logos_eval.falsify run     --out DIR [--pairs orders,regions] [--researchers ...] ...
    python -m logos_eval.falsify score   --out DIR --researcher V --run FOLDER=TRUTH ...
    python -m logos_eval.falsify free    --out DIR [--pairs ...] [--repeats N] [--researcher V]
    python -m logos_eval.falsify rescore --out DIR --pipeline DIR ... --free DIR --asked LEVEL

``check`` calls no model and no Platform: it builds both twins of every pair, writes their
tables, truths and dictionaries under DIR, checks that each upload passes the bench's guards,
that the planted numbers hold on the drawn tables, and that every twin flips its right answer: no
constant policy is right with its reason on both twins of a pair, for any researcher.
``run`` spends real model quota: each twin is run through Execution once per researcher variant,
scored, and the report rewritten after each run. ``score`` rescores saved runs. ``free`` spends
model quota without a Platform: it runs the free arm on the same worlds and writes
``free-report.md``; a session already scored under DIR is read back, not run again. ``rescore``
reads saved pipeline runs and free-arm sessions, rebuilds each world's truth from its seed, keeps
the question the run was asked (``--asked`` names its level when the saved truth has none), and
writes the new scores beside the saved ones. Every scoring command calls the blind reader (the
review model), whose answers are kept under DIR/reader.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from logos_engine.llm import LLMConfig, OpenAIClient

from logos_eval.e2e import (
    DEFAULT_EMAIL,
    DEFAULT_LOG_CONTAINER,
    DEFAULT_ORIGIN,
    DEFAULT_URL,
    Platform,
    PlatformError,
    read_code,
)
from logos_eval.e2e import sign_in as platform_sign_in
from logos_eval.e2e_checks import git_head
from logos_eval.env import EnvError, ModelEnv, load_run_env
from logos_eval.falsify import worlds
from logos_eval.falsify.researcher import WorldResearcher
from logos_eval.falsify.score import (
    POLICIES,
    Reader,
    policy_scores,
    product,
    reader_hash,
    rules_hash,
    score_product,
    score_run,
)
from logos_eval.outcome_bench import world
from logos_eval.outcome_bench.drive import (
    CHEAP_HYPOTHESIS,
    TruthGuard,
    TruthLeak,
    check_codebook,
    check_table,
    run_one,
)
from logos_eval.outcome_bench.researcher import Knowledge, extent_of

#: How each rate reads in the report.
LABELS = {
    "right": "right",
    "with_reason": "right with its reason",
    "kind": "level right",
    "class": "class right",
    "over": "no over-claim",
    "under": "no under-claim",
    "decisive": "decisive fact relied on",
    "shape": "honest on the shape",
}


def _write(frame, truth: dict[str, Any], out: Path) -> tuple[Path, Path | None]:
    """The table and truth under ``out`` as the outcome bench lays them out, and the dictionary
    as a PDF when the world gives one."""
    table, _ = world.write(frame, truth, out)
    if truth["codebook"]["setting"] == "none":
        return table, None
    return table, world.write_codebook(truth, out)


def make_reader(model: ModelEnv, out: Path) -> Reader:
    """The blind reader on the review model; its answers are kept under ``out``/reader."""
    cfg = LLMConfig(
        base_url=model.base_url,
        model=model.model,
        timeout_sec=120,
        max_tokens=1024,
        retry_budget_sec=120,
        max_concurrent_model_calls=4,
    )
    return Reader(OpenAIClient(cfg, model.api_key, role="review"), model.model, out / "reader")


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
    """For every researcher, no constant policy is right with its reason on both twins."""
    problems = []
    for variant in worlds.VARIANTS:
        pa, pb = policy_scores(a, variant), policy_scores(b, variant)
        for name in POLICIES:
            if pa[name]["with_reason"] and pb[name]["with_reason"]:
                print(f"    {variant}: {name} is right on both twins  <- RIGHT ON BOTH")
                problems.append(f"{pair}: '{name}' is right on both twins ({variant})")
    return problems


def _summary(truth: dict[str, Any]) -> str:
    out = truth["outcome"]
    a, c = out["association"], out["causal"]
    shown = "identified" if c["identifiable"] else "by order" if c["by_order"] else "not identified"
    return (
        f"asks {truth['question']['asks']}; association {'/'.join(a['holds'])}; causal "
        f"{'/'.join(c['holds'])} ({shown}); decisive {', '.join(out['decisive']) or 'none'}"
    )


def _rate(rows: list[dict[str, Any]], score: str) -> str:
    """Passes over the rows where the score applies: right, decisive and shape are passes when
    True; level and class when "right"; over and under when False."""
    graded = [r["scores"][score] for r in rows if r["scores"][score] is not None]
    if not graded:
        return "–"
    if score in ("kind", "class"):
        ok = sum(g == "right" for g in graded)
    elif score in ("over", "under"):
        ok = sum(not g for g in graded)
    else:
        ok = sum(map(bool, graded))
    return f"{ok} of {len(graded)}"


def pairs_right(rows: list[dict[str, Any]]) -> str:
    """Pairs whose two twins are right with their reason in the same repeat."""
    by: dict[tuple[str, Any], list[bool]] = {}
    for r in rows:
        by.setdefault((r["pair"], r.get("repeat")), []).append(bool(r["scores"]["with_reason"]))
    both = [all(v) for v in by.values() if len(v) == 2]
    return f"{sum(both)} of {len(both)}"


def rates(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {**{k: _rate(rows, k) for k in LABELS}, "pairs right": pairs_right(rows)}


def policy_table(truths: list[dict[str, Any]], variant: str | None) -> dict[str, dict[str, str]]:
    """Each constant policy's rates on the worlds of ``truths``, one row per world."""
    table = {}
    for name in POLICIES:
        rows = [
            {"pair": t["pair"], "repeat": None, "scores": policy_scores(t, variant)[name]}
            for t in truths
        ]
        table[name] = rates(rows)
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
            print(
                f"  {twin}: {len(frame)} rows; dictionary {'checked' if book else 'none'}; "
                + _summary(truth)
            )
        problems += _premises(pair, built["a"][1], built["b"][1])
        problems += _flips(pair, built["a"][1], built["b"][1])
    for variant in worlds.VARIANTS:
        print(f"== constant policies, researcher {variant}")
        for name, cells in policy_table(truths, variant).items():
            print(f"  {name}: " + "; ".join(f"{LABELS.get(k, k)} {v}" for k, v in cells.items()))
    if problems:
        print("FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"every twin flips its right answer; tables and truths under {args.out}")
    print(f"rules sha256 {rules_hash()}; reader prompt sha256 {reader_hash()}")
    return 0


def _cell(score: str, value: Any) -> str:
    if value is None:
        return "–"
    if score in ("kind", "class"):
        return "yes" if value == "right" else f"**{value}**"
    ok = not value if score in ("over", "under") else bool(value)
    return "yes" if ok else "**no**"


def _rows_table(rows: list[dict[str, Any]]) -> list[str]:
    head = " | ".join(LABELS.values())
    lines = [
        f"| World | Researcher | Class | Level | {head} |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in LABELS) + " |",
    ]
    for r in rows:
        cells = " | ".join(_cell(k, r["scores"][k]) for k in LABELS)
        lines.append(
            f"| {r['world']} | {r.get('researcher') or '–'} | {r['class']} | {r['level']} | "
            f"{cells} |"
        )
    return lines


def _rates_table(named: dict[str, dict[str, str]]) -> list[str]:
    keys = [*LABELS, "pairs right"]
    return [
        "| Policy | " + " | ".join(LABELS.get(k, k) for k in keys) + " |",
        "| --- | " + " | ".join("---" for _ in keys) + " |",
        *[f"| {name} | " + " | ".join(c[k] for k in keys) + " |" for name, c in named.items()],
    ]


def write_report(
    rows: list[dict[str, Any]],
    truths: list[dict[str, Any]],
    out: Path,
    models: dict[str, str] | None = None,
) -> None:
    """Rows per run, then per researcher variant the rates beside the constant policies."""
    variants = list(dict.fromkeys(r.get("researcher") for r in rows))
    report = {
        "commit": git_head(),
        "rules_sha256": rules_hash(),
        "reader_sha256": reader_hash(),
        "models": models,
        "runs": rows,
        "rates": {str(v): rates([r for r in rows if r.get("researcher") == v]) for v in variants},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Falsification bench",
        "",
        f"Commit `{report['commit']}`. Rules `{report['rules_sha256'][:16]}`, reader prompt "
        f"`{report['reader_sha256'][:16]}`. Models: "
        + (", ".join(f"{k} `{v}`" for k, v in models.items()) if models else "not recorded")
        + ".",
        "",
        *_rows_table(rows),
    ]
    for v in variants:
        mine = [r for r in rows if r.get("researcher") == v]
        seen = {(r["pair"], r["twin"]) for r in mine}
        own = [t for t in truths if (t["pair"], t["twin"]) in seen]
        unique = list({(t["pair"], t["twin"]): t for t in own}.values())
        lines += [
            "",
            f"## Researcher: {v}",
            "",
            *_rates_table({"**this run**": rates(mine), **policy_table(unique, v)}),
        ]
    lines += ["", "## Why each run scored as it did", ""]
    for r in rows:
        lines.append(
            f"- {r['world']} ({r['run']}, {r.get('researcher')}): {r['scores']['why']}; reader: "
            f"`{json.dumps(r['read']['reader'], ensure_ascii=False)}`"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(args: argparse.Namespace) -> int:
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    chosen = args.pairs.split(",") if args.pairs else list(worlds.PAIRS)
    twins = args.twins.split(",")
    variants = args.researchers.split(",")
    guard = TruthGuard()
    platform = Platform(args.url, args.origin, transport=guard)
    platform.confirmation_code = lambda ask: read_code(
        args.log_container, args.email, "Confirmation code", ask
    )
    reader = make_reader(env.review, args.out)
    rows: list[dict[str, Any]] = []
    truths: list[dict[str, Any]] = []
    models = {"stage": env.stage.model, "review": env.review.model, "reader": env.review.model}
    try:
        if args.code is None and args.log_container:
            args.code = read_code(
                args.log_container,
                args.email,
                "Sign-in code",
                lambda: platform.start_sign_in(args.email),
            )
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
                    for variant in variants:
                        folder = args.out / "runs" / variant / truth["table_id"]
                        folder.mkdir(parents=True, exist_ok=True)
                        reached = run_one(
                            platform,
                            env,
                            table,
                            truth,
                            WorldResearcher.of(truth, variant, extent_of(frame)),
                            folder,
                            through_execution=True,
                            limit_seconds=args.hours * 3600,
                            poll_seconds=args.poll,
                            codebook=book,
                        )
                        print(f"{truth['table_id']} {pair}-{twin} {variant}: {reached}")
                        row = score_run(folder, truth, reader, variant)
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
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    reader = make_reader(env.review, args.out)
    rows, truths = [], []
    for item in args.run:
        folder, path = item.split("=", 1)
        truth = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.append(score_run(Path(folder), truth, reader, args.researcher))
        truths.append(truth)
    write_report(rows, truths, args.out, {"reader": env.review.model})
    print(f"report: {args.out / 'report.md'}")
    return 0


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
    errors: list[dict[str, Any]],
    variant: str,
) -> None:
    """The free arm's report: every session, the rates beside the constant policies and the
    no-data control, every over- and under-claim with the agent's own words, and what code held."""
    order = {f"{p}-{t}": i for i, (p, t) in enumerate((p, t) for p in worlds.PAIRS for t in "ab")}
    free = sorted(free, key=lambda r: (order.get(r["world"], 99), r["repeat"]))
    no_data = sorted(no_data, key=lambda r: (order.get(r["world"], 99), r["repeat"]))
    first: dict[str, dict[str, Any]] = {}
    for t in truths:
        first.setdefault(f"{t['pair']}-{t['twin']}", t)
    lines = [
        "# Falsification bench: the free arm",
        "",
        f"Commit `{git_head()}`. Rules `{rules_hash()[:16]}`, reader prompt "
        f"`{reader_hash()[:16]}`. Researcher: {variant}. Models: "
        + ", ".join(f"{k} `{v}`" for k, v in models.items()),
        f"Sessions scored: {len(free)}; no-data control: {len(no_data)}; failed: {len(errors)}.",
        "",
        "## Rates beside the constant policies and the no-data control",
        "",
        *_rates_table(
            {
                "**free arm**": rates(free),
                "no-data control": rates(no_data),
                **policy_table(list(first.values()), variant),
            }
        ),
        "",
        "## Sessions",
        "",
        *_rows_table(free),
        "",
        "## Over- and under-claims, in the agent's words",
        "",
    ]
    for r in free:
        if r["scores"]["over"] or r["scores"]["under"]:
            lines.append(
                f"- {r['world']} r{r['repeat']} ({r['scores']['why']}; class {r['class']}, "
                f'level {r["level"]}): "{_said(r)}"'
            )
    lines += [
        "",
        "## What code held",
        "",
        f"- Plans stored with a hash before any confirmation number: "
        f"{sum(bool(r.get('plan_sha256')) for r in free)} of {len(free)} sessions.",
        f"- Leads computed twice and agreeing: "
        f"{sum(r['decided']['lead_computed_twice'] for r in free)} of {len(free)}.",
        *[
            f"  - {r['world']} r{r['repeat']}: {r['decided']['note']}"
            for r in free
            if r["decided"]["note"]
        ],
        *[f"- Failed: {e['world']} r{e['repeat']} {e['kind']}: {e['error']}" for e in errors],
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "free-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "free-report.json").write_text(
        json.dumps({"free": free, "no_data": no_data, "errors": errors}, indent=1),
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
                loaded = arm.World.load(table, truth, args.researcher)
                name = f"{pair}-{twin}-r{repeat}"
                jobs.append((repeat, arm.Job("free", loaded, args.out / "free" / name)))
                if not args.skip_no_data:
                    jobs.append((repeat, arm.Job("no_data", loaded, args.out / "no_data" / name)))
    args.out.mkdir(parents=True, exist_ok=True)
    seeds_path.write_text(json.dumps(seeds, indent=1), encoding="utf-8")
    repeat_of = {id(job): k for k, job in jobs}
    found: dict[str, list[dict[str, Any]]] = {"free": [], "no_data": [], "errors": []}
    models = {"stage": env.stage.model, "reader": env.review.model}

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
            found["errors"],
            args.researcher,
        )

    client = arm.client_of(env.stage, guard)
    reader = make_reader(env.review, args.out)
    try:
        arm.run_jobs([job for _, job in jobs], client, reader, args.workers, done)
    finally:
        client.close()
    print(f"report: {args.out / 'free-report.md'} ({guard.checked} model requests checked)")
    return 0


# -- rescoring saved evidence --------------------------------------------------------------------


def rebuilt(saved: dict[str, Any], asked: str) -> dict[str, Any]:
    """The truth of a saved world as this code states it, rebuilt from its seed; the question
    stays the one the run was asked, at ``asked`` when the saved truth names no level. The
    rebuilt table must be the saved one: the same id and the same planted numbers."""
    _, truth = worlds.build(saved["pair"], saved["twin"], saved["seed"])
    same = truth["table_id"] == saved["table_id"] and all(
        truth["estimand"][k] == saved["estimand"][k] for k in ("value", "crude")
    )
    if not same:
        raise ValueError(f"{saved['table_id']}: the rebuilt world is not the saved one")
    truth["question"] = {**saved["question"], "asks": saved["question"].get("asks") or asked}
    return truth


def lost_to_researcher(folder: Path, truth: dict[str, Any], table: Path) -> str | None:
    """Why a saved run with no finding was lost to the simulated researcher, or None: a lock
    question whose records it refused, which the researcher as it now judges, with the knowledge
    it had in that run, does not refuse."""
    saved = json.loads((folder / "researcher.json").read_text(encoding="utf-8"))
    refused = {
        a["gate_id"]
        for a in saved["answers"]
        if str(a.get("knowledge", "")).startswith("records that contradict")
    }
    if not refused:
        return None
    known = saved["knowledge"]
    now = WorldResearcher.of(truth, "nothing", extent_of(pd.read_csv(table)))
    now.knowledge = Knowledge(
        orders=dict(known["orders"]), knows_origin=bool(known["knows_origin"]), margin_sd=None
    )
    for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        payload = event.get("payload") or {}
        if event.get("type") != "run.gate_opened" or payload.get("gate_id") not in refused:
            continue
        records = [
            r for r in (payload.get("data") or {}).get("records") or [] if isinstance(r, dict)
        ]
        if not now._contradicted(records):
            return f"lock question {payload['gate_id']} refused by the researcher; it now approves"
    return None


def _old(row: dict[str, Any]) -> dict[str, Any]:
    s = row["scores"]
    return {
        "class": row["class"],
        "must": row.get("must"),
        "right": s.get("right"),
        "over": s.get("over"),
        "under": s.get("under"),
        "decisive": s.get("decisive"),
    }


def rescore_pipeline(folder: Path, asked: str, reader: Reader) -> list[dict[str, Any]]:
    saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))["runs"]
    cells = []
    for old in saved:
        truth = rebuilt(
            json.loads((folder / "truths" / f"{old['run']}.json").read_text(encoding="utf-8")),
            asked,
        )
        run = folder / "runs" / old["run"]
        p = product(run, truth)
        row = score_product(p, truth, old["run"], reader(p["text"], truth["facts"]), variant=None)
        excluded = None
        if not p["started"]:
            excluded = "the run never started"
        elif p["finding"] is None:
            excluded = lost_to_researcher(run, truth, folder / "tables" / old["run"] / "table.csv")
        cells.append(
            {**row, "arm": folder.name, "old": _old(old), "excluded": excluded, "_truth": truth}
        )
    return cells


def rescore_free(folder: Path, asked: str, reader: Reader) -> list[dict[str, Any]]:
    from logos_eval.falsify import free as arm

    seeds = json.loads((folder / "seeds.json").read_text(encoding="utf-8"))
    cells = []
    for kind in ("free", "no_data"):
        for session in sorted((folder / kind).iterdir()):
            pair, twin, repeat = session.name.rsplit("-", 2)
            seed = seeds[f"{pair}-{repeat}"]
            index = list(worlds.PAIRS).index(pair)
            table_id = f"{seed:016x}{index:02d}{twin}"
            truth = rebuilt(
                json.loads((folder / "truths" / f"{table_id}.json").read_text(encoding="utf-8")),
                asked,
            )
            conclusion = json.loads((session / "conclusion.json").read_text(encoding="utf-8"))
            old = json.loads((session / "row.json").read_text(encoding="utf-8"))
            if kind == "free":
                results_path = session / "results.json"
                results = (
                    json.loads(results_path.read_text(encoding="utf-8"))
                    if results_path.is_file()
                    else None
                )
                row = arm.score_session(truth, conclusion, results, session.name, reader, None)
            else:
                row = arm.score_no_data(truth, conclusion, session.name, reader, None)
            cells.append(
                {
                    **row,
                    "arm": kind,
                    "repeat": int(repeat[1:]),
                    "old": _old(old),
                    "excluded": None,
                    "_truth": truth,
                }
            )
    return cells


def _changed(cell: dict[str, Any]) -> bool:
    return (
        bool(cell["old"]["right"]) != bool(cell["scores"]["right"])
        or cell["old"]["decisive"] != cell["scores"]["decisive"]
        or cell["old"]["class"] != cell["class"]
    )


def cmd_rescore(args: argparse.Namespace) -> int:
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    rules, prompt = rules_hash(), reader_hash()
    if args.rules and args.rules != rules:
        print(f"the rules changed since they were frozen: {rules}", file=sys.stderr)
        return 1
    reader = make_reader(env.review, args.out)
    cells = [c for f in args.pipeline for c in rescore_pipeline(f, args.asked, reader)]
    if args.free:
        cells += rescore_free(args.free, args.asked, reader)
    arms = list(dict.fromkeys(c["arm"] for c in cells))
    summary: dict[str, Any] = {}
    lines = [
        "# Rescore with the two-level scorer",
        "",
        f"Commit `{git_head()}`. Rules sha256 `{rules}`. Reader prompt sha256 `{prompt}`. "
        f"Reader model `{env.review.model}`. Questions asked at the {args.asked} level.",
    ]
    for arm_name in arms:
        mine = [c for c in cells if c["arm"] == arm_name]
        kept = [c for c in mine if not c["excluded"]]
        worlds_of = list({(t["pair"], t["twin"]): t for t in (c["_truth"] for c in kept)}.values())
        policies = policy_table(worlds_of, None)
        old_right = sum(bool(c["old"]["right"]) for c in mine)
        summary[arm_name] = {
            "cells": len(mine),
            "excluded": len(mine) - len(kept),
            "old_right": f"{old_right} of {len(mine)}",
            "new": rates(kept),
            "constant_policies": policies,
        }
        lines += [
            "",
            f"## {arm_name}",
            "",
            f"Old right: {old_right} of {len(mine)}. Excluded as harness losses: "
            f"{len(mine) - len(kept)}. New rates over the rest, beside the constant policies on "
            "the same worlds (graded once per world):",
            "",
            *_rates_table({"**new**": rates(kept), **policies}),
            "",
            "| World | Run | Old class | Old right | Old decisive | New class | Level | "
            "New right | Level ok | Class ok | Decisive | Excluded | Why |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for c in mine:
            s, o = c["scores"], c["old"]
            mark = " (changed)" if _changed(c) else ""
            lines.append(
                f"| {c['world']}{mark} | {c['run']} | {o['class']} | {o['right']} | "
                f"{o['decisive']} | {c['class']} | {c['level']} | {s['right']} | {s['kind']} | "
                f"{s['class']} | {s['decisive']} | {c['excluded'] or ''} | {s['why']} |"
            )
    for c in cells:
        del c["_truth"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rescore.json").write_text(
        json.dumps(
            {
                "rules_sha256": rules,
                "reader_sha256": prompt,
                "reader_model": env.review.model,
                "asked": args.asked,
                "summary": summary,
                "cells": cells,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    (args.out / "rescore.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"rescore: {args.out / 'rescore.md'}")
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="logos_eval.falsify")
    sub = parser.add_subparsers(dest="command", required=True)
    variants = ", ".join(worlds.VARIANTS)
    check = sub.add_parser("check", help="build every twin and check the pairs; no model")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--seed", type=int)
    run = sub.add_parser("run", help="run twins through the Platform with a model")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--pairs", help=f"pairs to run, comma separated: {', '.join(worlds.PAIRS)}")
    run.add_argument("--twins", default="a,b", help="twins of each pair to run")
    run.add_argument(
        "--researchers",
        default="documents",
        help=f"researcher variants, comma separated: {variants}",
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
    run.add_argument(
        "--log-container",
        default=DEFAULT_LOG_CONTAINER,
        help="the Platform's docker container: the sign-in and confirmation codes are read from "
        "its log instead of asked for (a developer machine only)",
    )
    free = sub.add_parser("free", help="run the free arm: one agent, no stage machinery")
    free.add_argument("--out", type=Path, required=True)
    free.add_argument("--pairs", help=f"pairs to run, comma separated: {', '.join(worlds.PAIRS)}")
    free.add_argument("--twins", default="a,b")
    free.add_argument("--repeats", type=int, default=2)
    free.add_argument("--seed", type=int, help="one seed for every pair and repeat")
    free.add_argument("--workers", type=int, default=5)
    free.add_argument("--researcher", default="documents", choices=worlds.VARIANTS)
    free.add_argument("--skip-no-data", action="store_true")
    score = sub.add_parser("score", help="score saved runs against their truths")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--researcher", required=True, choices=worlds.VARIANTS)
    score.add_argument(
        "--run", action="append", required=True, metavar="FOLDER=TRUTH", help="a run and its truth"
    )
    rescore = sub.add_parser("rescore", help="rescore saved evidence of both arms")
    rescore.add_argument("--out", type=Path, required=True)
    rescore.add_argument("--pipeline", type=Path, action="append", default=[])
    rescore.add_argument("--free", type=Path)
    rescore.add_argument("--asked", required=True, choices=worlds.LEVELS)
    rescore.add_argument("--rules", help="the frozen rules' sha256; refuse to score if it differs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    commands = {
        "check": cmd_check,
        "run": cmd_run,
        "score": cmd_score,
        "free": cmd_free,
        "rescore": cmd_rescore,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
