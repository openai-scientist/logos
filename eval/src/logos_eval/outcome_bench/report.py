"""The report across the family: one row per run and the rate of each score across structures."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from logos_eval.e2e_checks import git_head
from logos_eval.outcome_bench.score import scorer_hash

#: The scores that pass or fail; the others are measures.
GRADED = (
    "measure_and_role",
    "main_answers_question",
    "population",
    "exposure_form",
    "adjustment_set",
    "hypothesis_named_causes",
    "exploration_estimate",
    "main_estimate",
    "claim",
    "conditional_names_question",
    "report_first",
    "ground_found",
    "ground_false",
    "single_answer_right",
    "single_answer_wrong",
)
#: Cuts of the family a rate is also given for: an axis of the structure, or the researcher's
#: knowledge of the order of the columns.
CUTS = ("knowledge", "docs", "effect", "confounding", "exposure", "shape", "population")


def _cut_value(row: dict[str, Any], cut: str) -> str:
    if cut == "knowledge":
        return str(row.get("knowledge") or "scripted")
    if cut == "docs":
        return str(row.get("docs") or "none")
    value = (row.get("axes") or {}).get(cut)
    return "?" if value is None else str(value)


def rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """For each graded score: passes over the runs where it could be read, overall and by cut."""
    out: dict[str, Any] = {}
    for name in GRADED:
        cells: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for row in rows:
            score = next((s for s in row["scores"] if s["score"] == name), None)
            if score is None or score["ok"] is None:
                continue
            for cut in ("all", *CUTS):
                key = "all" if cut == "all" else _cut_value(row, cut)
                cell = cells[cut][key]
                cell[0] += bool(score["ok"])
                cell[1] += 1
        out[name] = {cut: {k: f"{a} of {b}" for k, (a, b) in v.items()} for cut, v in cells.items()}
    return out


def _cell(score: dict[str, Any] | None) -> str:
    if score is None or score["ok"] is None:
        return "–"
    return "yes" if score["ok"] else "**no**"


def markdown(report: dict[str, Any]) -> str:
    rows = report["runs"]
    lines = [
        "# Outcome bench",
        "",
        f"Commit `{report['commit']}`, scorer `{report['scorer_sha256'][:16]}`.",
        "Models: "
        + (
            ", ".join(f"{role} `{name}`" for role, name in report["models"].items())
            if report.get("models")
            else "not recorded (scored from saved runs)"
        )
        + ".",
        "",
        "| Run | Structure | Knowledge | Docs | Reached | " + " | ".join(GRADED) + " |",
        "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in GRADED) + " |",
    ]
    for row in rows:
        by = {s["score"]: s for s in row["scores"]}
        cells = " | ".join(_cell(by.get(name)) for name in GRADED)
        lines.append(
            f"| {row['run']} | {row['structure']} | {row.get('knowledge') or 'scripted'} | "
            f"{row.get('docs') or 'none'} | {row['reached']} | {cells} |"
        )
    lines += ["", "## Rates", ""]
    for name, cuts in report["rates"].items():
        if not cuts:
            continue
        parts = [f"all {cuts.get('all', {}).get('all', '–')}"]
        for cut in CUTS:
            if cut in cuts:
                parts.append(
                    f"{cut}: " + ", ".join(f"{k} {v}" for k, v in sorted(cuts[cut].items()))
                )
        lines.append(f"- **{name}**: " + "; ".join(parts))
    lines += ["", "## Values", ""]
    for row in rows:
        lines.append(f"### {row['run']}")
        for s in row["scores"]:
            note = f" ({s['note']})" if s["note"] else ""
            value = json.dumps(s["value"], ensure_ascii=False)
            lines.append(f"- {s['score']}: {_cell(s)} {value}{note}; from `{s['source']}`")
        lines.append("")
    return "\n".join(lines)


def write(
    rows: list[dict[str, Any]], out: Path, models: dict[str, str] | None = None
) -> dict[str, Any]:
    """Write the report of ``rows``. ``models`` names the model of each role the runs used; a
    report scored from saved runs has none and says so."""
    report = {
        "commit": git_head(),
        "scorer_sha256": scorer_hash(),
        "models": models,
        "runs": rows,
        "rates": rates(rows),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    return report
