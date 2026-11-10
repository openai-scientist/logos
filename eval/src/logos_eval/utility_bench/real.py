"""The real-table part: the snapshot of a public Stack Overflow results file against the routing
the published questionnaire states.

    python -m logos_eval.utility_bench.real --year 2024 --file so2024.csv --out report.json

A random sample of the rows is read (the stage's run on 170 columns is long), with the question
"how does RemoteWork relate to JobSat". The file's SHA-256 goes into the report; the 2025 file is
the one ``so_survey`` pins, the 2024 file has no pin in this repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval.so_survey import _sha256
from logos_eval.utility_bench import snapshot, survey_key

SEED = 20261109
EXPOSURE, OUTCOME, COVARIATES = "RemoteWork", "JobSat", ["Age", "OrgSize"]
SKIPPED_NOTE = "a column of the key that this year's file does not hold is not scored"


def key_is_consistent(frame: pd.DataFrame, facts: list[dict[str, Any]]) -> dict[str, Any]:
    """A check of the key against the data, not a score of the stage: where the key names a gate
    column, no row outside the gate's answer may hold a value. A fact that fails is the key's fault
    (or the file's) and is reported apart."""
    broken = []
    for fact in facts:
        gate, levels = fact.get("gate_column"), fact.get("gate_levels")
        if not gate or not levels or gate not in frame or fact["column"] not in frame:
            continue
        outside = ~frame[gate].isin(levels) & frame[gate].notna()
        if int((outside & frame[fact["column"]].notna()).sum()):
            broken.append(fact["column"])
    return {"columns_that_contradict_the_key": sorted(set(broken))}


def run(path: Path, year: str, rows: int) -> dict[str, Any]:
    frame = pd.read_csv(path, low_memory=False)
    sample = frame.sample(n=min(rows, len(frame)), random_state=SEED).reset_index(drop=True)
    facts = survey_key.facts_of(survey_key.load_key(), year)
    wanted = [
        {"label": "exposure", "kind": "exposure", "columns": [EXPOSURE]},
        {"label": "outcome", "kind": "outcome", "columns": [OUTCOME]},
        {"label": "covariate", "kind": "covariate", "columns": COVARIATES},
    ]
    wanted = [{**r, "coverage": "exact"} for r in wanted]
    question = f"How does {EXPOSURE} relate to {OUTCOME}?"
    snap = snapshot.table_snapshot(sample, f"so{year}", question, wanted)
    pair = next((p for p in snap.get("pair_fitness") or [] if p["outcome"] == OUTCOME), None)
    return {
        "year": year,
        "file_sha256": _sha256(path),
        "rows_in_file": len(frame),
        "rows_read": len(sample),
        "columns": len(frame.columns),
        "seed": SEED,
        "note": SKIPPED_NOTE,
        "score": survey_key.score(facts, snap, list(sample.columns)),
        "key_check": key_is_consistent(frame, facts),
        "outcome_findings": [
            {k: f.get(k) for k in ("check_id", "columns", "levels", "counts")}
            for f in snap.get("findings") or []
            if OUTCOME in f["columns"]
        ],
        "pair_missing": None if pair is None else pair["missing"],
        "pair_ceiling": None if pair is None else pair["claim_ceiling"],
        "reported_checks": sorted({f["check_id"] for f in snap.get("findings") or []}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.utility_bench.real", description=__doc__)
    parser.add_argument("--year", required=True, choices=("2024", "2025"))
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.file, args.year, args.rows)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    score = {k: v for k, v in result["score"].items() if k != "rows"}
    print(json.dumps({**result, "score": score}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
