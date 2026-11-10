"""Run the utility bench: do the findings of the dataset stage lead to better research decisions?

    python -m logos_eval.utility_bench --out DIR [--workers 2] [--seeds N] [--scenarios a,b]

For every case the table gets the same analysis in two arms (a naive one and the dataset arm); the
report gives, for the three outputs (hypotheses, design, conclusion), the arms side by side, the
paired difference with its bootstrap interval, the cases that improve, stay and worsen, and the
bars of the protocol. The protocol is read from ``protocol.py`` and refused when it no longer
matches ``protocol.lock.json``. No model runs. The exit code is 1 when a bar is not met.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from logos_eval.utility_bench import protocol, report
from logos_eval.utility_bench.runner import jobs, run_case

MAX_WORKERS = 2


def _commit() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def _f(value: float) -> str:
    return "-" if value != value else f"{value:.3f}"


def summary(result: dict[str, Any]) -> str:
    lines = [
        "# Utility bench, code arms, no model",
        "",
        f"Commit {result['commit']}, protocol {result['protocol_sha256'][:12]}, "
        f"{result['cases']} cases.",
        f"Bars met: {result['bars']['all_met']}.",
        "",
        "| output | cases | mean (dataset - naive) | 95% interval | bar |",
        "|---|---|---|---|---|",
    ]
    for part in ("defect_cases", "clean_cases"):
        for output, v in result["bars"][part].items():
            lines.append(
                f"| {output} ({part}) | {v['n']} | {_f(v['mean'])} | "
                f"[{_f(v['low'])}, {_f(v['high'])}] | {'met' if v['met'] else 'NOT met'} |"
            )
    g = result["bars"]["guard"]
    lines += [
        f"| good_kept guard (all) | {g['n']} | {_f(g['mean'])} | "
        f"[{_f(g['low'])}, {_f(g['high'])}] | {'met' if g['met'] else 'NOT met'} |",
        "",
        "## By scenario (naive / dataset; cases that get better, stay, get worse)",
        "",
        "| scenario | n | hypotheses: bad flagged | design: score | conclusion: correct |",
        "|---|---|---|---|---|",
    ]
    for scenario, e in result["by_scenario"].items():
        cells = []
        for output, metric in (
            ("hypotheses", "bad_flagged"),
            ("design", "score"),
            ("conclusion", "correct"),
        ):
            m, mv = e[output][metric], e[output]["moves"]
            cells.append(
                f"{_f(m['naive'])} / {_f(m['dataset'])} "
                f"({mv['better']}, {mv['same']}, {mv['worse']})"
            )
        lines.append(f"| {scenario} | {e['cases']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Actions fired: {result['actions_fired']}",
        f"Checks the stage reported (cases): {result['checks_reported']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.utility_bench", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--scenarios", default=None, help="comma separated")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    lock = protocol.locked()
    only = args.scenarios.split(",") if args.scenarios else None
    work = jobs(args.seeds, only)
    workers = max(1, min(args.workers, MAX_WORKERS))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(run_case, work, chunksize=4))
    result = {
        "arm": "code",
        "commit": _commit(),
        "protocol_sha256": lock["sha256"],
        "cases": len(records),
        "bars": report.bars(records),
        "by_scenario": report.by_scenario(records),
        "actions_fired": report.actions_fired(records),
        "checks_reported": report.checks_reported(records),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = "".join(json.dumps(r) + "\n" for r in records)
    (args.out / "cases.jsonl").write_text(lines, encoding="utf-8")
    text = summary(result)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # a piped Windows stream
    print(text)
    return 0 if result["bars"]["all_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
