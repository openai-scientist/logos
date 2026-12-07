"""Run one system on every dataset of the key and write ``results.jsonl`` and ``report.md``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

from logos_eval.s1.adapters import ADAPTERS, Adapter
from logos_eval.s1.key import ROOT, BenchError, dataset_paths, file_problems, load_answers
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
    """One row per dataset. A crash is a row with ``error`` that caught nothing."""
    rows = []
    for dataset, spec in answers["datasets"].items():
        start = time.perf_counter()
        error = None
        try:
            report = adapter(dataset_paths(spec, raw), spec, connection or {})
            result = score(spec, json.loads(json.dumps(report)))
        except Exception as crash:
            traceback.print_exc()
            error = f"{type(crash).__name__}: {crash}"
            result = score(spec, {})
        seconds = round(time.perf_counter() - start, 3)
        rows.append(
            {"system": name, "dataset": dataset, **result, "seconds": seconds, "error": error}
        )
    return rows


BASELINE = "library"
#: The fake adapter echoes the key: it tests the scorer and is never a bench result.
MODEL_LINE = {"fake": "none (fake adapter: tests the scorer, not a bench result)"}
MUST_FIND_BAR = 0.8
FALSE_ALARM_BAR = 0.1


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


def criteria(rows: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> list[str]:
    """The pass criteria of S1 beside the counts of one system, on its worst repeat."""

    def line(text: str, passed: bool | None) -> str:
        return f"- {text}: {'not measured' if passed is None else 'pass' if passed else 'FAIL'}"

    found, total, broken, forbidden, alarms, clean = worst(rows)
    runs = len(by_repeat(rows))
    lines = [
        f"Each score is the worst of {runs} run(s).",
        "",
        line(
            f"must_find {found} of {total} (needs at least 80%)",
            found >= MUST_FIND_BAR * total,
        ),
        line(f"must_not broken {broken} of {forbidden} (needs 0)", broken == 0),
        line(
            f"clean datasets with a false alarm {alarms} of {clean} (needs at most 10%)",
            alarms <= FALSE_ALARM_BAR * clean if clean else None,
        ),
    ]
    if rows[0]["system"] == BASELINE:
        return lines + [f"- not below the baseline: this is the baseline `{BASELINE}`"]
    series = ("scorer_sha256", "answers_sha256")
    if not baseline or any(baseline[0][k] != rows[0][k] for k in series):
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
    return table + spread


def render_repeat(
    rows: list[dict[str, Any]], every: list[dict[str, Any]], baseline: list[dict[str, Any]] | None
) -> str:
    head = rows[0]
    lines = [
        f"# S1, tier {head['tier']}: system `{head['system']}`",
        "",
        f"- commit: `{head['commit']}`",
        f"- scorer sha256: `{head['scorer_sha256']}`",
        f"- answers sha256: `{head['answers_sha256']}`",
        f"- model: {MODEL_LINE.get(head['system'], 'not reported by the adapter')}",
        "",
        "| dataset | must_find | should_find | must_not broken | false alarms | seconds |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        must, should, never = r["must_find"], r["should_find"], r["must_not"]
        broken = broken_count(r)
        alarms = "no clean data" if r["false_alarms"] is None else r["false_alarms"]
        lines.append(
            f"| {r['dataset']}{' (crashed)' if r['error'] else ''} "
            f"| {must['found']} of {must['total']} | {should['found']} of {should['total']} "
            f"| {broken} of {never['total']} | {alarms} | {r['seconds']} |"
        )
    lines += ["", "Pass criteria:", "", *criteria(every, baseline or [])]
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


def run(system: str, raw: Path, out: Path, repeats: int = 3) -> tuple[str, bool]:
    """(the report, whether every dataset ran). Stops before running on a changed file."""
    if system not in ADAPTERS:
        raise BenchError(f"unknown system {system!r}; known: {', '.join(ADAPTERS)}")
    answers, answers_hash = load_answers()
    if problems := file_problems(answers, raw):
        raise BenchError("\n".join(["data differs from the key (run `fetch`):", *problems]))
    stamp = {
        "tier": answers["tier"],
        "commit": commit(),
        "scorer_sha256": scorer_hash(),
        "answers_sha256": answers_hash,
    }
    connection = connection_from_environment()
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
