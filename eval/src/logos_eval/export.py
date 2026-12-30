"""The export bundle of a batch report: Markdown and CSV/JSON a reader can check without the
bench, built from the very data the batch report is built from (``batch.build``) and its files.

    task bench -- report small --to small-v3 --bundle <dir>

writes ``<dir>/evaluation-report-bundle/``. Nothing here computes a number the report does not."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from logos_eval import batch, tables
from logos_eval.report import FAULTS

Json = dict[str, Any]
NAME = "evaluation-report-bundle"
CALIBRATION = tables.ROOT / "eval" / "calibration.jsonl"


def _sections(text: str) -> dict[str, str]:
    """The report's text cut at its second-level headings."""
    out: dict[str, str] = {}
    head = ""
    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            head = line[3:].strip()
        out[head] = out.get(head, "") + line
    return out


def _calibration() -> list[Json]:
    """One row per calibration cell: its studies, false conclusions and power, as kept."""
    if not CALIBRATION.is_file():
        return []
    rows = []
    for line in CALIBRATION.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cell = json.loads(line)
        wrong = cell.get("studies_with_a_false_conclusion") or {}
        found = ((cell.get("power") or {}).get("found") or {}).get("beyond_zero") or {}
        rows.append({
            "cell": cell.get("cell"), "studies": cell.get("studies"),
            "false_conclusions": wrong.get("count"), "of": wrong.get("of"),
            "false_rate": wrong.get("rate"), "false_low": wrong.get("low"),
            "false_high": wrong.get("high"), "power_found": found.get("rate"),
            "broken_studies": cell.get("broken_studies"), "as_expected": cell.get("as_expected"),
            "commit": (cell.get("platform") or {}).get("commit"),
            "source": "eval/calibration.jsonl",
        })  # fmt: skip
    return rows


def _datasets(made: Json) -> list[Json]:
    """Each source table (the cluster): its runs, cases and kinds of run."""
    held: dict[str, Json] = defaultdict(lambda: {"runs": 0, "cases": set(), "kinds": set()})
    for x in made["runs"]:
        at = held[x.get("table") or batch.UNKNOWN]
        at["runs"] += 1
        if x.get("case"):
            at["cases"].add(x["case"])
        at["kinds"].add(x.get("kind"))
    for c in made["plan"]:
        held[c.get("table") or batch.UNKNOWN]["cases"].add(c["case"])
    return [{"table": t, "runs": v["runs"], "cases": ", ".join(sorted(v["cases"])),
             "kinds": ", ".join(sorted(str(k) for k in v["kinds"]))}
            for t, v in sorted(held.items())]  # fmt: skip


def _comparisons(made: Json) -> list[Json]:
    """Each planned pair, with the comparator, the metric, the direction that is better and both
    values; a missing pair keeps its reason and gives no difference."""
    out = []
    for p in made["planned_pairs"]:
        out.append({
            "pair": p["plain_cell"], "logos": p["logos_runs"], "comparator": "plain agent",
            "comparator_runs": p["plain_runs"], "metric": "completion",
            "better": "higher (sign: LOGOS minus the comparator)",
            "logos_value": p["logos_completed"], "comparator_value": p["plain_completed"],
            "state": p["pair"], "limit": p["why_missing"],
        })  # fmt: skip
    for p in made["pairs"]:
        out.append({
            "pair": f"{p['plain_run']} / {p.get('logos_run')}", "logos": p.get("logos_run"),
            "comparator": "plain agent", "comparator_runs": p["plain_run"], "metric": "verdict",
            "better": "right", "logos_value": p.get("logos_verdict"),
            "comparator_value": p.get("plain_verdict"),
            "logos_value_earlier": p.get(f"logos_verdict{batch.EARLIER}"),
            "comparator_value_earlier": p.get(f"plain_verdict{batch.EARLIER}"),
            "state": "read" if batch.pair_valid(p) else "missing",
            "limit": batch.pair_missing_why(p) or p.get("pairing"),
        })  # fmt: skip
    return out


def _performance(made: Json) -> list[Json]:
    split = {s["run"]: s for s in made["latency_split"]}
    keys = ("wall", "model", "tools", "retries", "waiting_for_the_person",
            "waiting_for_critics", "not_told_apart")  # fmt: skip
    return [{"run": x["run"], "platform": x.get("platform"), "kind": x.get("kind"),
             **{k: x.get(k) for k in (*batch.TOKENS, "usd", "usd_cached", "usd_with_setup")},
             **{f"seconds_{k}": (split.get(x["run"]) or {}).get(k) for k in keys}}
            for x in made["runs"]]  # fmt: skip


def _evidence(made: Json, folder: Path) -> Json:
    """Each report cell back to its runs, its filter, its score files and the hashed files."""
    cells = [{"cell": f"{r['platform']} / {r['kind']} / {r.get('runs')} runs / {r['metric']}",
              "n": r["n"], "of": r["of"], "runs": (r.get("run_ids") or "").split(", "),
              "filter": f"{r.get('runs')} runs of the batch's ledger in this platform version "
                        "and kind"}
             for table in ("operations", "operations_extra", "operations_plain")
             for r in made.get(table) or []]  # fmt: skip
    return {
        "report": str(folder / "report.md"),
        "cells": cells,
        "score_files": {x["run"]: x.get("score_file") for x in made["runs"]},
        "scorers": made["scorers"],
        "files": made["manifest"]["files"],
        "how_to_check": "sha256 of each file against `files`; "
        "`task bench -- trace <run> <event or key>` follows a number back",
        "read_access": "the person and the bench team; the runs hold no secret, keys are kept "
        "out of the run folders",
    }


def bundle(made: Json, text: str, folder: Path, to: Path) -> Path:
    """Write the bundle of one batch report under ``to``."""
    home = to / NAME
    if (home / "README.md").exists():
        raise FileExistsError(f"{home} holds a bundle already: name a new folder")
    home.mkdir(parents=True, exist_ok=True)
    parts = _sections(text)
    titles = batch.SECTIONS
    readme = parts.get("", "") + "\n" + parts.get(titles[0], "")
    readme += ("\n## Files\n\nmethodology.md, metrics.md, limitations.md and the CSV/JSON beside "
               "them come from the same data as `batch-reports/report.md`. Reproduce: "
               f"`task bench -- report {made['batch']} --to <new folder>` from the archived "
               "evidence; no model is called.\n")  # fmt: skip
    (home / "README.md").write_text(readme, encoding="utf-8")
    (home / "methodology.md").write_text(parts.get(titles[1], ""), encoding="utf-8")
    shutil.copyfile(batch.METRICS, home / "metrics.md")
    (home / "limitations.md").write_text(parts.get(titles[7], ""), encoding="utf-8")
    tables_ = {
        "dataset-summary.csv": _datasets(made),
        "experiment-matrix.csv": made["plan"],
        "results.csv": made["runs"],
        "comparisons.csv": _comparisons(made),
        "performance.csv": _performance(made),
        "improvements.csv": made["faults"],
        "calibration-summary.csv": _calibration(),
    }
    for name, rows in tables_.items():
        if rows:
            batch.write_csv(home / name, rows)
        else:
            (home / name).write_text("no rows\n", encoding="utf-8")
    # the catalogue the report read, not the file as it is now
    if made.get("faults_bytes") is not None:
        (home / "faults.jsonl").write_bytes(made["faults_bytes"])
    else:
        shutil.copyfile(FAULTS, home / "faults.jsonl")
    (home / "evidence-index.json").write_text(
        json.dumps(_evidence(made, folder), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    reports = home / "batch-reports" / folder.name
    reports.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if path.name == NAME:
            continue
        if path.is_dir():
            shutil.copytree(path, reports / path.name)
        else:
            shutil.copyfile(path, reports / path.name)
    return home
