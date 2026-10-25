"""The JSON report and the gate table printed at the end of a run."""

from __future__ import annotations

import json
from pathlib import Path

from tests.bench.gates import GateResult


def _rate(count: int, seeds: int) -> float:
    return count / seeds if seeds else 0.0


def _entry(chunk: dict) -> dict:
    seeds = chunk["seeds"]
    verdicts = chunk["target_verdicts"]
    gate: GateResult | None = chunk["gate"]
    return {
        "family": chunk["family"],
        "scenario": chunk["scenario"],
        "seeds": seeds,
        "target_verdicts": verdicts,
        "target_verdict_rates": {k: _rate(v, seeds) for k, v in verdicts.items()},
        "target_supported_rate": _rate(verdicts.get("supported", 0), seeds),
        "target_not_computed": chunk["target_not_computed"],
        "null_rows_any_supported": chunk["null_rows_any_supported"],
        "null_rows_any_supported_rate": _rate(chunk["null_rows_any_supported"], seeds),
        "target_interval_covers_truth": chunk["target_interval_covers_truth"],
        "target_interval_coverage_rate": _rate(chunk["target_interval_covers_truth"], seeds),
        "gate": gate.to_json() if gate else None,
    }


def build_report(chunks: list[dict], settings: dict, elapsed_seconds: float) -> dict:
    entries = [_entry(chunk) for chunk in chunks]
    return {
        "settings": settings,
        "elapsed_seconds": round(elapsed_seconds, 1),
        "passed": all(e["gate"]["passed"] for e in entries if e["gate"] is not None),
        "gates_failed": [
            f"{e['family']}/{e['scenario']}: {e['gate']['gate']}"
            for e in entries
            if e["gate"] is not None and not e["gate"]["passed"]
        ],
        "results": entries,
    }


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def format_gate_table(report: dict) -> str:
    lines = [f"{'family':<24}{'scenario':<24}{'gate':<22}{'x/n':>10}{'rate':>8}{'p':>9}  result"]
    for entry in report["results"]:
        gate = entry["gate"]
        if gate is None:
            continue
        p_value = "-" if gate["p_value"] is None else f"{gate['p_value']:.3f}"
        lines.append(
            f"{entry['family']:<24}{entry['scenario']:<24}{gate['gate']:<22}"
            f"{gate['successes']:>5}/{gate['trials']:<4}{gate['rate']:>8.3f}{p_value:>9}  "
            f"{'pass' if gate['passed'] else 'FAIL'}"
        )
    lines.append(f"all gates pass: {report['passed']} ({report['elapsed_seconds']} s)")
    return "\n".join(lines)
