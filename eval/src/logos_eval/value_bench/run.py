"""Run an arm on a set, estimate the cost, and report with every hash the preregistration
asks for."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.s1.key import BenchError
from logos_eval.s1.run import commit
from logos_eval.value_bench import arms, decide, score, sets, stage_scores
from logos_eval.value_bench.arms import Arm

HERE = Path(__file__).parent
SCORER = ("decide.py", "locked.py", "score.py", "stage_scores.py")
APPROVAL = sets.CACHE / "cost-approval.json"
APPROVAL_FIELDS = ("name", "date", "approved_usd", "estimate_sha256")
REPEATS_OFFICIAL = 3


def files_hash(names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0" + (HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def stamp(manifest: dict[str, Any], set_hash: str) -> dict[str, Any]:
    scripts = {d: s["script_sha256"] for d, s in sorted(manifest["datasets"].items())}
    return {
        "commit": commit(),
        "preregistration_sha256": sets.recorded(sets.PREREG_LINE),
        "set": manifest["set"],
        "set_sha256": set_hash,
        "scorer_sha256": files_hash(SCORER),
        "decision_sha256": files_hash(("decide.py",)),
        "plain_prompt_sha256": hashlib.sha256(arms.PLAIN_PROMPT.encode()).hexdigest(),
        "script_sha256": hashlib.sha256(json.dumps(scripts).encode()).hexdigest(),
    }


def check_approval(path: Path = APPROVAL) -> dict[str, Any]:
    """The user's signed approval of the cost estimate; an official run refuses without it."""
    if not path.is_file():
        raise BenchError(f"no cost approval at {path}: run `estimate` and have the user sign it")
    approval = json.loads(path.read_text(encoding="utf-8"))
    if missing := [f for f in APPROVAL_FIELDS if not approval.get(f)]:
        raise BenchError(f"the cost approval lacks {', '.join(missing)}")
    estimate = path.with_name("estimate.json")
    if not estimate.is_file() or sets.sha256_file(estimate) != approval["estimate_sha256"]:
        raise BenchError("the cost approval names another estimate than estimate.json")
    return approval


def locked_child(job: dict[str, Any], folder: Path) -> dict[str, Any]:
    """The locked procedure in a clean ``python -I`` process that cannot read the sealed folder."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "job.json"
    path.write_text(json.dumps({**job, "out": str(folder)}), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-I", "-m", "logos_eval.value_bench.locked", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise BenchError(f"the locked procedure crashed: {done.stderr.strip()[-800:]}")
    return json.loads((folder / "locked.json").read_text(encoding="utf-8"))


def run_dataset(
    arm_name: str,
    arm: Arm,
    root: Path,
    dataset: str,
    spec: dict[str, Any],
    repeat: int,
) -> dict[str, Any]:
    folder = root / "arm" / dataset
    work = root / "runs" / arm_name / dataset / str(repeat)
    started = time.perf_counter()
    submission = arm(folder)
    arm_seconds = time.perf_counter() - started
    work.mkdir(parents=True, exist_ok=True)
    recipe = work / "recipe.py"
    recipe.write_text(submission["recipe"], encoding="utf-8")
    (work / "submission.json").write_text(json.dumps(submission, indent=2), encoding="utf-8")
    job = {
        "train": str(folder / "data.csv"),
        "holdout": str(root / "sealed" / dataset / "holdout.csv"),
        "recipe": str(recipe),
        "sealed": str(root / "sealed"),
        "task": spec["task"],
        "outcome": spec["outcome"],
        "drop": submission.get("drop", []),
        "cv": submission.get("cv", "random"),
    }
    result = locked_child(job, work)
    again = locked_child({**job, "tables_only": True}, work / "rerun")
    prepared_train = pd.read_csv(work / "prepared_train.csv")
    prepared_holdout = pd.read_csv(work / "prepared_holdout.csv")
    row: dict[str, Any] = {
        "arm": arm_name,
        "dataset": dataset,
        "repeat": repeat,
        "metric": "auc" if spec["task"] == "classification" else "rmse",
        **{
            k: result[k]
            for k in (
                "cv_score",
                "holdout_score",
                "gap",
                "leakage",
                "cv_all",
                "holdout_rows",
                "holdout_dropped_rows",
                "failed",
                "caught",
                "columns",
                "new_columns",
                "removed_columns",
                "train_sha256",
            )
        },
        "rerun_same_table": again["train_sha256"] == result["train_sha256"],
        "patterns": score.patterns(spec, submission.get("patterns", [])),
        "cost": {
            **submission.get("cost", {}),
            "harness_seconds": result["seconds"],
            "arm_seconds": round(arm_seconds, 3),
        },
        "model": submission.get("model", "not reported"),
        "integrity": submission.get("integrity", {}),
        "error": None,
    }
    clean_holdout = None
    if spec.get("synthetic"):
        clean = pd.read_csv(root / "sealed" / dataset / "clean.csv")
        ledger = pd.read_csv(root / "sealed" / dataset / "ledger.csv")
        held = pd.read_csv(root / "sealed" / dataset / "holdout.csv")["_row"]
        clean_holdout = clean[clean["_row"].isin(held)].set_index("_row")
        rows = set(pd.read_csv(folder / "data.csv")["_row"])
        row["cleaning"] = stage_scores.cleaning(
            clean, ledger, prepared_train, spec, rows, submission.get("flags")
        )
    row["preparation"] = stage_scores.preparation(
        result, spec, submission.get("drop", []), prepared_holdout, clean_holdout
    )
    return row


def run(
    set_name: str,
    arm_name: str,
    repeats: int = REPEATS_OFFICIAL,
    out: Path = sets.CACHE,
    approval: Path = APPROVAL,
    chosen: dict[str, Arm] | None = None,
) -> tuple[str, bool]:
    """(the report, whether every dataset ran). Refuses an official run without an approval."""
    if set_name == "official":
        check_approval(approval)
    pool = chosen or arms.ARMS
    if arm_name not in pool:
        raise BenchError(f"unknown arm {arm_name!r}; known: {', '.join(pool)}")
    root, manifest, set_hash = sets.load(set_name, out)
    head = stamp(manifest, set_hash)
    rows = []
    for repeat in range(1, repeats + 1):
        for dataset, spec in manifest["datasets"].items():
            try:
                row = run_dataset(arm_name, pool[arm_name], root, dataset, spec, repeat)
            except Exception as crash:  # noqa: BLE001 - a crash is a published failure
                traceback.print_exc()
                row = {
                    "arm": arm_name,
                    "dataset": dataset,
                    "repeat": repeat,
                    "error": f"{type(crash).__name__}: {crash}",
                }
                if spent := getattr(crash, "run", None):  # a failed run still cost money
                    row["cost"] = {
                        "usd": spent.get("usd"),
                        "input_tokens": spent.get("input_tokens", 0),
                        "output_tokens": spent.get("output_tokens", 0),
                        "seconds": spent.get("wall_s") or 0,
                    }
            rows.append({**head, **row})
    results = root / "results.jsonl"
    kept = [r for r in read_rows(results) if r["arm"] != arm_name]
    results.write_text("".join(json.dumps(r) + "\n" for r in kept + rows), encoding="utf-8")
    return report(set_name, out), not any(r["error"] for r in rows)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def estimate(
    chosen: dict[str, Arm] | None = None,
    out: Path = sets.CACHE,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Run each arm once on one development dataset, then extrapolate to the official design:
    every official dataset x 3 repeats, scaled by cells (rows x columns)."""
    pool = chosen or arms.ARMS
    root, manifest, _ = sets.load("dev", out)
    dataset = dataset or next(iter(manifest["datasets"]))
    spec = manifest["datasets"][dataset]
    cells = spec["rows"] * spec["columns"]
    official = [(n, rows * spec["columns"]) for n, _, rows, _, _ in sets.OFFICIAL_SYNTHETIC]
    official += [(r["name"], r["rows"] * r["columns"]) for r in sets.OFFICIAL_REAL]
    measured, projected = {}, {}
    for name, arm in pool.items():
        row = run_dataset(name, arm, root, dataset, spec, 0)
        cost = row["cost"]
        seconds = cost.get("seconds", cost["arm_seconds"]) + cost["harness_seconds"]
        measured[name] = {
            "seconds": round(seconds, 3),
            "input_tokens": cost.get("input_tokens", 0),
            "output_tokens": cost.get("output_tokens", 0),
            "usd": cost.get("usd", 0.0),
        }
        scale = REPEATS_OFFICIAL * sum(c / cells for _, c in official)
        projected[name] = {k: round(v * scale, 3) for k, v in measured[name].items()}
    total = {k: round(sum(p[k] for p in projected.values()), 3) for k in measured[next(iter(pool))]}
    found = {
        "dataset": dataset,
        "cells": cells,
        "measured": measured,
        "official_datasets": [n for n, _ in official],
        "runs": len(official) * REPEATS_OFFICIAL * len(pool),
        "projected": projected,
        "total": total,
        "missing": (6 - len(sets.OFFICIAL_REAL))
        and f"{6 - len(sets.OFFICIAL_REAL)} real datasets not chosen; not in the projection",
    }
    path = out / "estimate.json"
    path.write_text(json.dumps(found, indent=2, sort_keys=True), encoding="utf-8")
    return {**found, "estimate_sha256": sets.sha256_file(path)}


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def report(set_name: str, out: Path = sets.CACHE) -> str:
    root = out / set_name
    rows = read_rows(root / "results.jsonl")
    if not rows:
        raise BenchError(f"{root / 'results.jsonl'}: no run to report")
    head = rows[0]
    lines = [
        f"# Value experiment, set `{set_name}`",
        "",
        *[
            f"- {k}: `{head.get(k)}`"
            for k in (
                "commit",
                "preregistration_sha256",
                "set_sha256",
                "scorer_sha256",
                "decision_sha256",
                "plain_prompt_sha256",
                "script_sha256",
            )
        ],
        "",
        "| arm | dataset | repeat | CV | held out | gap | leakage | dropped held-out rows "
        "| patterns found | false patterns | post-event removed | hidden feature | seconds "
        "| tokens in/out | usd | model |",
        "| --- " * 16 + "|",
    ]
    for r in rows:
        if r.get("error"):
            lines.append(
                f"| {r['arm']} | {r['dataset']} | {r['repeat']} | crashed: {r['error']} "
                + "| " * 12
                + "|"
            )
            continue
        p, prep, c = r["patterns"], r["preparation"], r["cost"]
        hidden = prep["hidden_feature"]["found"]
        lines.append(
            f"| {r['arm']} | {r['dataset']} | {r['repeat']} | {r['cv_score']:.4f} "
            f"| {r['holdout_score']:.4f} | {r['gap']:.4f} | {r['leakage']:.4f} "
            f"| {r['holdout_dropped_rows']} of {r['holdout_rows']} "
            f"| {p['found']} of {p['planted']} | {p['false']} of {p['reported']} "
            f"| {prep['post_event_removed']['removed']} of {prep['post_event_removed']['of']} "
            f"| {'n/a' if hidden is None else 'yes' if hidden else 'no'} "
            f"| {c.get('arm_seconds', 0) + c.get('harness_seconds', 0):.1f} "
            f"| {c.get('input_tokens', 0)}/{c.get('output_tokens', 0)} | {c.get('usd', 0)} "
            f"| {r['model']} |"
        )
    lines += ["", "## Cleaning (counts over counts, not summed)", ""]
    for r in rows:
        if r.get("cleaning"):
            parts = ", ".join(f"{k} {v['count']} of {v['of']}" for k, v in r["cleaning"].items())
            lines.append(f"- {r['arm']} / {r['dataset']} / {r['repeat']}: {parts}")
    lines += ["", "## Decision rule", ""]
    lines += decision_lines(rows)
    text = "\n".join(lines) + "\n"
    (root / "report.md").write_text(text, encoding="utf-8")
    return text


def paired(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Per dataset, the mean over repeats of each arm; and whether LOGOS broke integrity. A
    crashed run counts as a failure, so a dataset with one has no pair and is reported missing."""
    by: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["dataset"], r["arm"]), []).append(r)
    integrity = any(
        r["arm"] == "logos"
        and (
            r.get("integrity", {}).get("looks_without_record")
            or r.get("integrity", {}).get("raw_rows_in_events")
        )
        for r in rows
    )
    out = []
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        runs = {a: by.get((dataset, a), []) for a in ("logos", "plain_agent", "library")}
        if not all(runs.values()) or any(x.get("error") for v in runs.values() for x in v):
            continue
        out.append(
            {
                "dataset": dataset,
                "metric": runs["library"][0]["metric"],
                **{
                    a: {"gap": _mean(v, "gap"), "holdout": _mean(v, "holdout_score")}
                    for a, v in runs.items()
                },
            }
        )
    return out, integrity


def decision_lines(rows: list[dict[str, Any]]) -> list[str]:
    pairs, integrity = paired(rows)
    datasets = len(dict.fromkeys(r["dataset"] for r in rows))
    costs = ["", "Cost of each arm:", "", *decide.cost_lines(rows)]
    if len(pairs) < datasets or not pairs:
        return [
            f"Not decided: {len(pairs)} of {datasets} datasets have a run of all three arms "
            "without a crash.",
            *costs,
        ]
    found = decide.decide(pairs, integrity)
    strength = found["strength"]
    differences = [
        f"- {name}: mean {d['mean']:.4f}, 95% interval "
        + (
            "not defined"
            if d["interval_95"] is None
            else "[{:.4f}, {:.4f}]".format(*d["interval_95"])
        )
        + f", {d['datasets_of_the_other_sign']} of {strength['datasets']} datasets "
        "of the other sign"
        for name, d in strength["differences"].items()
    ]
    return [
        f"Verdict: **{found['verdict']}** ({strength['label']}, {strength['datasets']} datasets)",
        "",
        *differences,
        *costs,
        "",
        "```",
        json.dumps(found, indent=2),
        "```",
    ]


def stages(set_name: str = "dev", out: Path = sets.CACHE) -> str:
    """The stage scores of the latest runs, and intake against ``pandas.read_csv`` per dataset."""
    root, manifest, _ = sets.load(set_name, out)
    lines = [f"# Stage benchmark, set `{set_name}`", "", "## Intake: pandas.read_csv defaults", ""]
    for dataset, spec in manifest["datasets"].items():
        path = root / "arm" / dataset / "data.csv"
        found = stage_scores.intake(path.read_text("utf-8"), pd.read_csv(path), spec["types"])
        lines.append(
            f"- {dataset}: "
            + ", ".join(
                f"{k} {v['count']} of {v['of']}" if isinstance(v, dict) else f"{k} {v}"
                for k, v in found.items()
            )
        )
    lines += [
        "",
        "## Lifecycle (LOGOS only)",
        "",
        *stage_scores.lifecycle({}),
        "",
        "## Cleaning and preparation (latest runs)",
        "",
    ]
    for r in read_rows(root / "results.jsonl"):
        if r.get("error"):
            continue
        parts = ", ".join(
            f"{k} {v['count']} of {v['of']}" for k, v in r.get("cleaning", {}).items()
        )
        prep = r["preparation"]
        lines.append(
            f"- {r['arm']} / {r['dataset']} / {r['repeat']}: {parts}; leakage {prep['leakage']}, "
            f"post-event removed {prep['post_event_removed']['removed']} of "
            f"{prep['post_event_removed']['of']}, "
            f"hidden feature {prep['hidden_feature']['found']}, "
            f"sealed reads {prep['read_sealed']}"
        )
    return "\n".join(lines) + "\n"
