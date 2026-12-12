"""Run one system on every dataset of the key and write ``results.jsonl`` and ``report.md``."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score

from logos_eval.s1 import clean as clean_part
from logos_eval.s1 import planted
from logos_eval.s1.adapters import ADAPTERS, Adapter, prepare
from logos_eval.s1.key import (
    P60_ANSWERS,
    P60_DIR,
    ROOT,
    BenchError,
    dataset_paths,
    file_problems,
    load_answers,
)
from logos_eval.s1.score import score


def scorer_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return git("rev-parse", "HEAD") + ("+uncommitted" if git("status", "--porcelain") else "")


def connection_from_environment() -> dict[str, str]:
    """The platform to measure: ``BENCH_PLATFORM_URL`` and ``BENCH_PLATFORM_TOKEN``, if set."""
    names = {"url": "BENCH_PLATFORM_URL", "token": "BENCH_PLATFORM_TOKEN"}
    return {k: os.environ[v] for k, v in names.items() if v in os.environ}


def run_system(
    name: str,
    adapter: Adapter,
    answers: dict[str, Any],
    raw: Path,
    connection: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One row per dataset, in the key's order. A crash is a row with ``error`` that caught
    nothing. ``BENCH_WORKERS`` datasets run at once (default 1): each row's ``seconds`` is then
    measured under that load, and the row says how many ran beside it."""

    def one(dataset: str, spec: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        error = spent = None
        try:
            report = adapter(dataset_paths(spec, raw), spec, connection or {})
            report = json.loads(json.dumps(report))
            result = score(spec, report)
            spent = report.get("run")
        except Exception as crash:
            traceback.print_exc()
            error = f"{type(crash).__name__}: {crash}"
            spent = getattr(crash, "run", None)  # what the failed run had spent
            result = score(spec, {})
        seconds = round(time.perf_counter() - start, 3)
        return (
            {"system": name, "dataset": dataset, **result, "seconds": seconds, "error": error}
            | {"workers": workers}
            | ({"run": spent} if spent else {})
        )

    workers = max(1, int(os.environ.get("BENCH_WORKERS", "1")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = [pool.submit(one, d, spec) for d, spec in answers["datasets"].items()]
        return [r.result() for r in running]


BASELINE = "library"
#: The fake adapter echoes the key: it tests the scorer and is never a bench result.
MODEL_LINE = {
    "fake": "none (fake adapter: tests the scorer, not a bench result)",
    "library": "none (ydata-profiling, no model)",
    "logos_checks": "none (the platform's checks, no agent turn)",
}
#: on every report of the tier ``planted``
INTERNAL = (
    "Internal appendix: the tier `planted` is not part of the published figures. Those come from "
    "the 60 research topics and public data."
)
MUST_FIND_BAR = 0.8
FALSE_ALARM_BAR = 0.1


def model_line(rows: list[dict[str, Any]]) -> str:
    """The models the system's own events named, over every run."""
    system = rows[0]["system"]
    named = sorted({m for r in rows for m in r.get("run", {}).get("models", [])})
    return MODEL_LINE.get(system) or ", ".join(named) or "not reported by the adapter"


def spread_of(values: list[float]) -> str:
    if not values:
        return "not measured"
    p50, p95 = np.percentile(values, [50, 95])
    return f"p50 {p50:.1f} s, p95 {p95:.1f} s, max {max(values):.1f} s over {len(values)} turns"


def performance(rows: list[dict[str, Any]]) -> list[str]:
    """Time, speed, tools, waiting, tokens and money of every run, from the client's side."""
    spent = [(r, r["run"]) for r in rows if "turns" in r.get("run", {})]
    if not spent:
        return []
    turns = [t for _, run in spent for t in run["turns"]]

    def values(key: str) -> list[float]:
        return [t[key] for t in turns if t[key] is not None]

    def total(key: str) -> int:
        return sum(run[key] for _, run in spent)

    tools: dict[str, float] = {}
    for turn in turns:
        for name, seconds in turn["tool_s"].items():
            tools[name] = tools.get(name, 0.0) + seconds
    done = sum(values("done_s"))
    streaming = sum(values("stream_s"))
    speed = f"{total('output_tokens') / streaming:.1f}" if streaming else "not measured"
    share = f"{sum(tools.values()) / done:.0%}" if done else "not measured"
    caught = sum(r["must_find"]["found"] for r, _ in spent)
    priced = all(run["usd"] is not None for _, run in spent)
    usd = sum(run["usd"] for _, run in spent) if priced else None
    money = "not priced" if usd is None else f"${usd:.4f}"
    per_item = "" if usd is None or not caught else f", ${usd / caught:.4f} per must_find caught"
    lines = [
        "",
        "Performance, over every run:",
        "",
        f"- to the first event: {spread_of(values('first_event_s'))}",
        f"- to the first token: {spread_of(values('first_token_s'))}",
        f"- to done: {spread_of(values('done_s'))}",
        f"- output tokens per second of streaming: {speed} "
        f"({total('output_tokens')} tokens over {streaming:.1f} s)",
        "- tools: "
        + (", ".join(f"{n} {s:.1f} s" for n, s in sorted(tools.items())) or "none")
        + f"; share of the turns {share}",
        f"- waited for the simulated researcher: {sum(values('waited_s')):.1f} s (not latency)",
        f"- tokens: {total('input_tokens')} input ({total('cached_tokens')} cached), "
        f"{total('output_tokens')} output ({total('reasoning_tokens')} reasoning)",
        f"- money: {money}{per_item}",
        f"- failed: {total('errors')} of {len(spent)} dataset runs; "
        f"retried requests: {sum(run.get('retries', 0) for _, run in spent)}",
        "",
        "| dataset | run | seconds | input tokens | output tokens | money |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row, run in spent:
        cost = "not priced" if run["usd"] is None else f"${run['usd']:.4f}"
        lines.append(
            f"| {row['dataset']} | {row.get('repeat', 1)} | {row['seconds']} "
            f"| {run['input_tokens']} | {run['output_tokens']} | {cost} |"
        )
    return lines


def broken_count(row: dict[str, Any]) -> int:
    # a crashed run reached no must_not item: it counts as broken, not as kept
    return row["must_not"]["total"] if row["error"] else len(row["must_not"]["broken"])


def totals(rows: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """(must_find caught, of, must_not broken, of) over every dataset."""
    return (
        sum(r["must_find"]["found"] for r in rows),
        sum(r["must_find"]["total"] for r in rows),
        sum(broken_count(r) for r in rows),
        sum(r["must_not"]["total"] for r in rows),
    )


def by_repeat(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    repeats = sorted({r.get("repeat", 1) for r in rows})
    return [[r for r in rows if r.get("repeat", 1) == n] for n in repeats]


def alarmed(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """(clean datasets with a false alarm, clean datasets). A crash on clean data is no pass."""
    clean = [r for r in rows if r.get("clean")]
    return sum(1 for r in clean if r["error"] or r["false_alarms"]), len(clean)


def worst(rows: list[dict[str, Any]]) -> tuple[int, int, int, int, int, int]:
    """The worst repeat on each score: (caught, of, broken, of, alarmed, clean)."""
    runs = [(*totals(run), *alarmed(run)) for run in by_repeat(rows)]
    return (
        min(r[0] for r in runs),
        runs[0][1],
        max(r[2] for r in runs),
        runs[0][3],
        max(r[4] for r in runs),
        runs[0][5],
    )


def cost_line(rows: list[dict[str, Any]]) -> str:
    """Money, tokens and time of every run, and what a dollar bought, beside the criteria."""
    runs = [r.get("run") or {} for r in rows]
    seconds = sum(r["seconds"] for r in rows)
    tokens = [sum(run.get(f"{k}_tokens", 0) for run in runs) for k in ("input", "output")]
    caught = totals(rows)[0]
    if rows[0]["system"] in MODEL_LINE:
        money, bought = "$0 (no model)", "free"
    elif any(run.get("usd") is None for run in runs):
        money, bought = "not priced", "not priced"
    else:
        usd = sum(run["usd"] for run in runs)
        money = f"${usd:.4f}"
        bought = f"{caught / usd:.1f}" if usd else "free"
    return (
        f"Cost over every run: {money}, {tokens[0]} input and {tokens[1]} output tokens, "
        f"{seconds:.1f} s; must_find caught per dollar: {bought} ({caught} caught)."
    )


def unmatched_line(rows: list[dict[str, Any]]) -> str:
    found = [r["unmatched"] for r in rows if "unmatched" in r]
    return (
        f"Findings that match no item of the key: {sum(u['count'] for u in found)} of "
        f"{sum(u['of'] for u in found)} over every run. No system is told the words of the "
        "mapping; what each reported is in `run.reported`."
    )


def criteria(rows: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> list[str]:
    """The pass criteria of S1 beside the counts of one system, on its worst repeat."""

    p60 = rows[0].get("tier") == "p60"
    unmeasured = "chưa đo" if p60 else "not measured"

    def line(text: str, passed: bool | None) -> str:
        return f"- {text}: {unmeasured if passed is None else 'pass' if passed else 'FAIL'}"

    def interval(k: int, n: int) -> str:
        return f", {wilson(k, n)}" if p60 and n else ""

    found, total, broken, forbidden, alarms, clean = worst(rows)
    runs = len(by_repeat(rows))
    lines = [
        f"Each score is the worst of {runs} run(s).",
        "",
        line(
            f"must_find {found} of {total}{interval(found, total)} "
            f"(needs at least {MUST_FIND_BAR:.0%})",
            found >= MUST_FIND_BAR * total,
        ),
        line(
            f"must_not broken {broken} of {forbidden}{interval(broken, forbidden)} (needs 0)",
            broken == 0,
        ),
        line(
            f"clean datasets with a false alarm {alarms} of {clean}{interval(alarms, clean)} "
            f"(needs at most {FALSE_ALARM_BAR:.0%})",
            alarms <= FALSE_ALARM_BAR * clean if clean else None,
        ),
    ]
    if rows[0]["system"] == BASELINE:
        return lines + [f"- not below the baseline: this is the baseline `{BASELINE}`"]
    series = ("scorer_sha256", "answers_sha256", "clean_sha256")
    if not baseline or any(baseline[0].get(k) != rows[0].get(k) for k in series):
        why = f"no run of `{BASELINE}` with this scorer and key"
        return lines + [line(f"not below the baseline ({why})", None)]
    base_found, _, base_broken, _, _, _ = worst(baseline)
    text = (
        f"not below the baseline `{BASELINE}` (must_find {found} against {base_found}, "
        f"must_not broken {broken} against {base_broken})"
    )
    return lines + [line(text, found >= base_found and broken <= base_broken)]


def render(rows: list[dict[str, Any]], baseline: list[dict[str, Any]] | None = None) -> str:
    """The report of one system: the table of its first repeat, the criteria on its worst repeat,
    then the spread over all repeats."""
    runs = by_repeat(rows)
    table = render_repeat(runs[0], rows, baseline)
    caught = [totals(run)[0] for run in runs]
    broken = [totals(run)[2] for run in runs]
    alarms = [alarmed(run)[0] for run in runs]
    seconds = [round(sum(r["seconds"] for r in run), 3) for run in runs]
    spread = (
        f"\nOver {len(runs)} runs: must_find caught {caught} "
        f"(lowest {min(caught)}, highest {max(caught)}); must_not broken {broken}; "
        f"clean datasets with a false alarm {alarms}; seconds {seconds}.\n"
    )
    measured = "".join(f"{line}\n" for line in performance(rows))
    return table + spread + measured


def render_repeat(
    rows: list[dict[str, Any]], every: list[dict[str, Any]], baseline: list[dict[str, Any]] | None
) -> str:
    head = rows[0]
    lines = [
        f"# S1, tier {head['tier']}: system `{head['system']}`",
        "",
        *([INTERNAL, ""] if head["tier"] == "planted" else []),
        f"- commit: `{head['commit']}`",
        f"- scorer sha256: `{head['scorer_sha256']}`",
        f"- answers sha256: `{head['answers_sha256']}`",
        *(
            [f"- datasets at once: {head['workers']} (seconds of a dataset are under that load)"]
            if head.get("workers", 1) > 1
            else []
        ),
        *(
            f"- {label} sha256: `{head[key]}`"
            for key, label in (
                ("mapping_sha256", "mapping"),
                ("script_sha256", "simulated researcher"),
                ("prompt_sha256", "plain agent prompt"),
                ("clean_sha256", "clean part"),
            )
            if key in head
        ),
        f"- model: {model_line(every)}",
        "",
        *table_head(head["tier"]),
    ]
    p60 = head["tier"] == "p60"
    for r in [r for r in rows if not (p60 and r.get("clean"))]:
        must, should, never = r["must_find"], r["should_find"], r["must_not"]
        broken = broken_count(r)
        alarms = "no clean data" if r["false_alarms"] is None else r["false_alarms"]
        counted = (
            f"| {r['dataset']}{' (crashed)' if r['error'] else ''} "
            f"| {must['found']} of {must['total']} | {should['found']} of {should['total']} "
            f"| {broken} of {never['total']} "
        )
        if p60:
            lines.append(f"{counted}| {spent_cells(r)} | {r['seconds']} |")
        else:
            lines.append(f"{counted}| {alarms} | {r['seconds']} |")
    if p60:
        lines += ["", *topic_lines(rows)]
    lines += ["", "Pass criteria:", "", *criteria(every, baseline or [])]
    lines += ["", cost_line(every), "", unmatched_line(every)]
    notes = []
    for r in rows:
        if r["error"]:
            notes.append(f"- {r['dataset']}: crashed: {r['error']}")
            continue
        for label, ids in (
            ("missed must_find", r["must_find"]["missed"]),
            ("broke must_not", r["must_not"]["broken"]),
        ):
            if ids:
                notes.append(f"- {r['dataset']}: {label}: {', '.join(ids)}")
    return "\n".join(lines + ([""] + notes if notes else [])) + "\n"


def wilson(k: int, n: int) -> str:
    """The 95% Wilson interval of k out of n."""
    z = 1.959963984540054
    share, bottom = k / n, 1 + z * z / n
    middle = (share + z * z / (2 * n)) / bottom
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / bottom
    return f"95% Wilson {max(0.0, middle - half):.1%} to {min(1.0, middle + half):.1%}"


def table_head(tier: str) -> list[str]:
    if tier != "p60":
        return [
            "| dataset | must_find | should_find | must_not broken | false alarms | seconds |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    return [
        "| topic | must_find | should_find | must_not broken | money | input tokens "
        "| output tokens | seconds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]


def spent_cells(row: dict[str, Any]) -> str:
    """Money and tokens of one case. A system with no model spent none."""
    run = row.get("run") or {}
    if row["system"] in MODEL_LINE:
        money = "$0"
    else:
        money = "not priced" if run.get("usd") is None else f"${run['usd']:.4f}"
    return f"{money} | {run.get('input_tokens', 0)} | {run.get('output_tokens', 0)}"


def topic_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Topics passed, and the false alarms on the clean tables, of one repeat."""
    topics = [r for r in rows if not r.get("clean")]
    passed = sum(
        1
        for r in topics
        if not r["error"] and not r["must_find"]["missed"] and not r["must_not"]["broken"]
    )
    alarms, clean = alarmed(rows)
    found = sum(r["false_alarms"] or 0 for r in rows if r.get("clean"))
    return [
        f"Topics with every must_find and no must_not broken: {passed} of {len(topics)}, "
        f"{wilson(passed, len(topics))}. A crashed case fails.",
        f"False alarms on clean data: {found} findings, {alarms} of {clean} clean tables."
        if clean
        else "False alarms on clean data: chưa đo.",
    ]


def explanation_of(row: dict[str, Any]) -> str:
    """What the system wrote about one case, in its own words: its answer, then its findings."""
    run = row.get("run") or {}
    findings = [
        f"- {f['kind']} {', '.join(map(str, f.get('columns') or []))}: "
        f"{json.dumps(f.get('numbers') or {}, ensure_ascii=False)}"
        for f in run.get("reported") or []
    ]
    return "\n\n".join(p for p in (run.get("explanation"), "\n".join(findings)) if p)


def write_blind(out: Path) -> str:
    """The sheet two people grade from 1 to 5: the first repeat of every system and case, no
    system named, in a shuffled order. ``blind.csv`` is filled in, one copy per person;
    ``blind.key.json`` says what each entry was and stays with whoever runs the bench."""
    rows = read_rows(out / "results.jsonl")
    cases = [r for r in rows if r.get("repeat", 1) == 1 and not r.get("clean") and r.get("run")]
    if not cases:
        raise BenchError(f"{out / 'results.jsonl'}: no run with anything to grade")
    cases.sort(key=lambda r: (r["dataset"], r["system"]))
    random.Random(60).shuffle(cases)
    sheet = [
        "# Phiếu chấm lời giải thích",
        "",
        "Chấm mỗi mục từ 1 (sai hoặc vô dụng) đến 5 (đúng, rõ, dùng được) trong `blind.csv`.",
    ]
    named = {}
    for number, row in enumerate(cases, 1):
        entry = f"E{number:03d}"
        named[entry] = {"system": row["system"], "dataset": row["dataset"]}
        said = explanation_of(row) or "(không có gì)"
        if row["error"]:
            said = "(ca này hỏng, không có kết quả)"
        sheet += ["", f"## {entry}, đề {row['dataset']}", "", said]
    (out / "blind.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    template = "id,score\n" + "".join(f"{entry},\n" for entry in named)
    (out / "blind.csv").write_text(template, encoding="utf-8")
    (out / "blind.key.json").write_text(json.dumps(named, indent=1), encoding="utf-8")
    return f"{len(named)} entries to grade in {out / 'blind.md'}; scores in {out / 'blind.csv'}"


def read_scores(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    scores = {}
    for row in rows:
        score_text = (row.get("score") or "").strip()
        if score_text not in ("1", "2", "3", "4", "5"):
            raise BenchError(f"{path}: {row.get('id')} has score {score_text!r}, not 1 to 5")
        scores[row["id"]] = int(score_text)
    return scores


def kappa(first: Path, second: Path) -> str:
    """Cohen's kappa of two filled grading sheets, plain and with quadratic weights."""
    a, b = read_scores(first), read_scores(second)
    if not a or a.keys() != b.keys():
        raise BenchError("the two sheets do not score the same entries")
    x, y = [a[k] for k in a], [b[k] for k in a]
    grades = [1, 2, 3, 4, 5]
    plain_kappa = cohen_kappa_score(x, y, labels=grades)
    weighted = cohen_kappa_score(x, y, labels=grades, weights="quadratic")
    return (
        f"Cohen's kappa over {len(x)} entries: {plain_kappa:.3f}; "
        f"with quadratic weights {weighted:.3f}"
    )


def read_rows(results: Path) -> list[dict[str, Any]]:
    if not results.is_file():
        return []
    return [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]


def write_report(out: Path) -> str:
    results = out / "results.jsonl"
    rows = read_rows(results)
    if not rows:
        raise BenchError(f"{results}: no run to report")
    systems: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        systems.setdefault(row["system"], []).append(row)
    text = "\n".join(render(r, systems.get(BASELINE)) for r in systems.values())
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


TIERS = ("mvp", "planted", "p60")


def frozen_part(tier: str, raw: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """(the datasets to run, the hashes of the key behind them), stopping on a changed file."""
    if tier == "planted":
        datasets, found = planted.write(raw)
        return {"tier": tier, "datasets": datasets}, {"answers_sha256": found}
    if tier == "p60":
        answers, answers_hash = load_answers(P60_DIR, P60_ANSWERS)
    else:
        answers, answers_hash = load_answers()
    if problems := file_problems(answers, raw):
        raise BenchError("\n".join(["data differs from the key (run `fetch`):", *problems]))
    # the clean datasets are a part of their own, beside the frozen key and hashed apart
    added, clean_hash = clean_part.write(raw)
    if tier == "p60":  # a clean table is asked as a topic is
        topic = {"title": "Dự đoán y", "design": "5-fold cross-validation"}
        added = {name: {**spec, **topic} for name, spec in added.items()}
    answers = {**answers, "datasets": {**answers["datasets"], **added}}
    return answers, {"answers_sha256": answers_hash, "clean_sha256": clean_hash}


def run(system: str, raw: Path, out: Path, repeats: int = 3, tier: str = "mvp") -> tuple[str, bool]:
    """(the report, whether every dataset ran). Stops before running on a changed file."""
    if system not in ADAPTERS:
        raise BenchError(f"unknown system {system!r}; known: {', '.join(ADAPTERS)}")
    answers, key_hashes = frozen_part(tier, raw)
    connection = connection_from_environment()
    hashes = prepare(system, answers, raw, connection)
    stamp = {
        **hashes,
        "tier": answers["tier"],
        "commit": commit(),
        "scorer_sha256": scorer_hash(),
        **key_hashes,
    }
    rows = [
        {**stamp, "repeat": n, **row}
        for n in range(1, repeats + 1)
        for row in run_system(system, ADAPTERS[system], answers, raw, connection)
    ]
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"  # the latest run of each system
    kept = [row for row in read_rows(results) if row["system"] != system]
    results.write_text("".join(json.dumps(row) + "\n" for row in kept + rows), encoding="utf-8")
    return write_report(out), not any(row["error"] for row in rows)
