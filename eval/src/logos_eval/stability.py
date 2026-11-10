"""How much the choices of a chain vary between repeats, counted from saved run folders.

    python -m logos_eval.stability --out report.json --markdown report.md [--note TEXT] FOLDER...

Each folder is one saved chain (``objects/*.json``, ``events.jsonl``, ``run.json``). The report
groups the chains by the digest of the table they ran on and, per table, counts what varied:
the pairs of exposure and outcome that were tested, the adjustment set of each pair, the verdict
and the gate of each effect, and the tokens and minutes of each stage. It calls no model.

A spread is plain counting and always sits beside the number of runs it counts: distinct values
over runs, the share of runs that hold the most common value, Jaccard overlap for sets, and the
minimum, median and maximum for tokens and minutes. It is not a score or a rate, and a few chains
show a direction only. A chain that lacks a needed object is listed as incomplete and is never
counted as a value. The report holds no estimate, interval, p value or row.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
)

from logos_eval.e2e_checks import STAGES, Saved, load_saved, stage_facts

NEEDED = {
    "dataset snapshot": HANDOFF_SCHEMAS[DatasetSnapshot],
    "hypothesis set": HANDOFF_SCHEMAS[HypothesisSet],
    "analysis plan": HANDOFF_SCHEMAS[AnalysisPlan],
    "evidence bundle": HANDOFF_SCHEMAS[EvidenceBundle],
}
UNKNOWN = "(none)"


def read_chain(folder: Path) -> Saved:
    """The saved files of one chain; older folders keep one ``events_<stage>.jsonl`` per stage."""
    saved = load_saved(folder)
    if saved.events:
        return saved
    events = [
        json.loads(line)
        for path in sorted(folder.glob("events_*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return replace(saved, events=events)


def _names(value: Any) -> tuple[str, ...]:
    return tuple(value) if isinstance(value, list) else ()


def table_digest(snapshot: Mapping[str, Any]) -> str:
    digests = sorted(str(s.get("sha256")) for s in snapshot.get("sources") or [] if s.get("sha256"))
    return "+".join(digests) or UNKNOWN


def chain_choices(saved: Saved) -> dict[str, Any]:
    """What one complete chain chose: pairs, the adjustment set and the outcome of each pair."""
    plan = saved.objects[NEEDED["analysis plan"]]
    bundle = saved.objects[NEEDED["evidence bundle"]]
    pair_of: dict[str, str] = {}
    main_id: dict[str, Any] = {}
    adjustment: dict[str, tuple[str, ...]] = {}
    for hypothesis in plan.get("hypotheses") or []:
        program = hypothesis.get("program") or {}
        if not program.get("exposure") or not program.get("outcome"):
            continue
        pair = (
            f"{' + '.join(_names(program['exposure']))} -> {' + '.join(_names(program['outcome']))}"
        )
        pair_of[hypothesis.get("id")] = pair
        main_id[hypothesis.get("id")] = program.get("experiment_id")
        adjustment[pair] = tuple(sorted(_names(program.get("covariates"))))
    verdicts: dict[str, str] = {}
    gates: dict[str, str] = {}
    for item in bundle.get("verdicts") or []:
        hypothesis_id = item.get("hypothesis_id")
        pair = pair_of.get(hypothesis_id)
        # a robustness fork shares the hypothesis id: only the main analysis speaks for the pair
        if pair is not None and item.get("experiment_id") == main_id[hypothesis_id]:
            verdicts[pair] = str(item.get("verdict"))
            gates[pair] = str(item.get("gate"))
    facts = stage_facts(saved)
    return {
        "pairs": sorted(set(pair_of.values())),
        "adjustment": adjustment,
        "verdicts": verdicts,
        "gates": gates,
        "tokens": {k: (facts[k]["tokens"] or {}).get("total") for k in STAGES},
        "minutes": {k: facts[k]["minutes"] for k in STAGES},
    }


# -- counting -------------------------------------------------------------------------------------


def _label(value: Any) -> str:
    return (
        ", ".join(value) if isinstance(value, (tuple, list)) and value else str(value or "(empty)")
    )


def categorical(values: Sequence[Any]) -> dict[str, Any]:
    """Distinct values, and how many runs hold each, over the runs counted."""
    counts = Counter(_label(v) for v in values)
    top = counts.most_common(1)[0][1] if counts else 0
    return {
        "runs": len(values),
        "distinct": len(counts),
        "agree_with_most_common": f"{top} of {len(values)}",
        "counts": dict(counts.most_common()),
    }


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    left, right = set(a), set(b)
    union = left | right
    return round(len(left & right) / len(union), 2) if union else 1.0


def sets_spread(sets: Sequence[Sequence[str]]) -> dict[str, Any]:
    out = categorical([tuple(sorted(set(s))) for s in sets])
    overlaps = [jaccard(a, b) for a, b in combinations(sets, 2)]
    out["jaccard_min"] = min(overlaps) if overlaps else None
    out["jaccard_mean"] = round(sum(overlaps) / len(overlaps), 2) if overlaps else None
    return out


def numbers_spread(values: Sequence[float | None]) -> dict[str, Any]:
    held = [v for v in values if v is not None]
    if not held:
        return {"runs": 0, "of_runs": len(values)}
    return {
        "runs": len(held),
        "of_runs": len(values),
        "min": min(held),
        "median": statistics.median(held),
        "max": max(held),
    }


def table_report(chains: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """The spread of every choice over the complete chains of one table."""
    runs = list(chains.values())
    pairs = sorted({p for c in runs for p in c["pairs"]})
    per_pair: dict[str, Any] = {}
    for pair in pairs:
        having = [c for c in runs if pair in c["pairs"]]
        per_pair[pair] = {
            "tested_in": f"{len(having)} of {len(runs)} runs",
            "adjustment_set": sets_spread([c["adjustment"][pair] for c in having]),
            "verdict": categorical([c["verdicts"].get(pair, "(none)") for c in having]),
            "gate": categorical([c["gates"].get(pair, "(none)") for c in having]),
        }
    return {
        "runs": sorted(chains),
        "number_of_runs": len(runs),
        "pairs_tested": sets_spread([c["pairs"] for c in runs]),
        "per_pair": per_pair,
        "tokens": {k: numbers_spread([c["tokens"][k] for c in runs]) for k in STAGES},
        "minutes": {k: numbers_spread([c["minutes"][k] for c in runs]) for k in STAGES},
    }


def build_report(folders: Sequence[Path], note: str = "") -> dict[str, Any]:
    by_table: dict[str, dict[str, dict[str, Any]]] = {}
    incomplete: list[dict[str, Any]] = []
    for folder in folders:
        saved = read_chain(folder)
        missing = [name for name, schema in NEEDED.items() if schema not in saved.objects]
        if missing:
            incomplete.append({"run": str(folder), "missing": missing})
            continue
        digest = table_digest(saved.objects[NEEDED["dataset snapshot"]])
        by_table.setdefault(digest, {})[str(folder)] = chain_choices(saved)
    return {
        "note": note,
        "counting": "plain counts of saved chains; a few chains show a direction, not a rate",
        "tables": {digest: table_report(chains) for digest, chains in sorted(by_table.items())},
        "incomplete": incomplete,
    }


# -- output ---------------------------------------------------------------------------------------


def _line(name: str, spread: Mapping[str, Any]) -> str:
    text = f"- {name}: {spread['distinct']} distinct in {spread['runs']} runs; "
    text += f"{spread['agree_with_most_common']} hold the most common value"
    if spread.get("jaccard_min") is not None:
        text += f"; overlap min {spread['jaccard_min']}, mean {spread['jaccard_mean']}"
    return text + f" ({'; '.join(f'{k} x{v}' for k, v in spread['counts'].items())})"


def _range(name: str, spread: Mapping[str, Any]) -> str:
    if not spread["runs"]:
        return f"- {name}: no value in {spread['of_runs']} runs"
    return (
        f"- {name}: min {spread['min']}, median {spread['median']}, max {spread['max']} "
        f"({spread['runs']} of {spread['of_runs']} runs)"
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Stability of repeated chains", ""]
    if report["note"]:
        lines += [f"Note: {report['note']}", ""]
    lines += [report["counting"] + ".", ""]
    for digest, table in report["tables"].items():
        lines += [f"## Table {digest[:12]} ({table['number_of_runs']} runs)", ""]
        lines += [_line("pairs tested", table["pairs_tested"]), ""]
        for pair, spread in table["per_pair"].items():
            lines += [f"### {pair} (tested in {spread['tested_in']})", ""]
            lines += [
                _line("adjustment set", spread["adjustment_set"]),
                _line("verdict", spread["verdict"]),
                _line("gate", spread["gate"]),
                "",
            ]
        lines += ["### Tokens per stage", ""]
        lines += [_range(k, v) for k, v in table["tokens"].items()] + [""]
        lines += ["### Minutes per stage", ""]
        lines += [_range(k, v) for k, v in table["minutes"].items()] + [""]
    if report["incomplete"]:
        lines += ["## Incomplete runs (not counted)", ""]
        lines += [f"- {i['run']}: missing {', '.join(i['missing'])}" for i in report["incomplete"]]
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="logos_eval.stability", description=__doc__.splitlines()[0]
    )
    parser.add_argument("folders", type=Path, nargs="+", metavar="FOLDER", help="a saved chain")
    parser.add_argument("--out", type=Path, required=True, help="the JSON report to write")
    parser.add_argument("--markdown", type=Path, required=True, help="the markdown report to write")
    parser.add_argument("--note", default="", help="text printed in the report")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    missing = [f for f in args.folders if not f.is_dir()]
    if missing:
        print(f"no such folder: {', '.join(map(str, missing))}", file=sys.stderr)
        return 2
    report = build_report(args.folders, args.note)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(
        f"{sum(t['number_of_runs'] for t in report['tables'].values())} runs counted in "
        f"{len(report['tables'])} tables, {len(report['incomplete'])} incomplete"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
