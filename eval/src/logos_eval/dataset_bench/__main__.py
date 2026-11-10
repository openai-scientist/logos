"""Run the dataset bench on the code arm, with no model.

    python -m logos_eval.dataset_bench --out DIR [--seeds 20] [--repeats 5] [--workers 1]

Writes report.json, the score of every table (scores.jsonl) and summary.md. The exit code is 1 when
a limit of the gate failed. A limit nothing in the run can measure does not fail the run and does
not count as met: the gate status is then ``incomplete`` and summary.md lists the limit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from logos_eval.dataset_bench.code_arm import scored
from logos_eval.dataset_bench.score import aggregate
from logos_eval.dataset_bench.tables import LEVELS, SEEDS, catalogue

#: What the summary prints in place of a count that nothing in the run could measure.
NOT_MEASURED = "không đo được"


def _commit() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def _row(kind: str, entry: dict[str, Any]) -> str:
    cells = []
    for level in LEVELS:
        cell = entry["levels"].get(level)
        cells.append(f"{cell['hit']}/{cell['tables']} ({cell['touched']})" if cell else "-")
    note = "" if entry["scored"] else " (not scored)"
    return f"| {kind}{note} | " + " | ".join(cells) + " |"


def _dangerous(time: dict[str, Any]) -> str:
    if not time["measured"]:
        return (
            f"Dangerous time labels: {NOT_MEASURED} (no mediator, collider or later column carries "
            "a label; only an arm that writes time labels can measure this)"
        )
    return (
        f"Dangerous time labels: {time['dangerous_before']} before the exposure, "
        f"{time['dangerous_confirmed']} of them confirmed, in {time['measured_tables']} tables"
    )


def summary(report: dict[str, Any]) -> str:
    """The report in a page of Markdown."""
    head = " | ".join(LEVELS)
    time = report["time_labels"]
    lines = [
        f"# Dataset bench, {report['arm']} arm",
        "",
        f"Commit {report['commit']}, {report['tables']} tables, {report['seeds']} seeds.",
        f"Gate status: {report['gate']['status']}.",
        "",
        f"| defect (hit/tables, in brackets any report on its column) | {head} |",
        "|---|---|---|---|",
        *(_row(kind, entry) for kind, entry in report["recall"].items()),
        "",
        f"False alarms on {report['false_alarms_clean']['tables']} clean tables (tables, rate):",
        *(
            f"- {kind}: {e['tables']}, {e['rate']}"
            for kind, e in report["false_alarms_clean"]["by_kind"].items()
        ),
        "",
        f"Notes on clean tables: {report['notes_on_clean']}",
        f"Time labels: {time['labelled']} of {time['columns']} columns labelled, abstain rate "
        f"{time['abstain_rate']}",
        _dangerous(time),
        f"Measure: {report['measure']}",
        f"Stability: {report['stability']}",
        "",
        "Gate failures:",
        *(f"- {line}" for line in report["gate"]["failed"]),
        "",
        f"Limits {NOT_MEASURED} (not counted as met):",
        *(f"- {line}" for line in report["gate"]["not_measured"]),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.dataset_bench", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    jobs = [(spec, args.repeats) for spec in catalogue(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(scored, jobs, chunksize=8))
    scores = [score for score, _ in results]
    report = {
        "arm": "code",
        "commit": _commit(),
        "seeds": args.seeds,
        "repeats": args.repeats,
        **aggregate(scores, [s for _, s in results if s]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = "".join(json.dumps(s) + "\n" for s in scores)
    (args.out / "scores.jsonl").write_text(lines, encoding="utf-8")
    text = summary(report)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # a piped Windows stream
    print(text)
    return 1 if report["gate"]["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
