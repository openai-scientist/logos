"""The intake checks of Spec 5, section 3, run again by code on every table, topic and case.

Each row says passes or fails and lists what failed in words; nothing here lowers a bar to keep
a count. Tables: the source, its licence and the hash of the file; the rows against the source
page; the documentation names the columns. Topics: ``topics.topic_checks``. Cases: the case is
built and records its seal, its smallest difference and its outcome's range; ``verify`` is run
only when asked, since it draws each case 400 times."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from logos_eval import plant, tables, topics, truth

Json = dict[str, Any]
HERE = Path(__file__).resolve().parents[2]
SPEC, SOURCES, SPLIT = (HERE / "tables" / n for n in ("spec.json", "sources.json", "split.json"))
PUBLIC = HERE.parent / ".cache" / "bench" / "public"
#: the share of a table's columns its documentation must name for a person to read it
NAMED = 0.5


def _read(path: Path) -> Json:
    return json.loads(path.read_text(encoding="utf-8"))


def check_tables() -> list[Json]:
    spec = {t["table"]: t for t in _read(SPEC)["tables"]}
    sources = _read(SOURCES)["tables"]
    split = _read(SPLIT)
    out = []
    for name, t in sorted(spec.items()):
        src, intake, failed = sources.get(name) or {}, t.get("intake") or {}, []
        if not src.get("url") or not (src.get("id") or src.get("doi")):
            failed.append("no official page or id")
        if not src.get("files") or not all(f.get("sha256") for f in src["files"]):
            failed.append("no hash of the raw file")
        if not src.get("paid_batches"):
            failed.append(f"licence unclear: {src.get('licence') or 'none'}")
        if intake.get("rows_match_source") is False:
            failed.append(f"{t['rows']} rows, the source page says {intake.get('rows_on_source')}")
        named = intake.get("columns_named_in_documentation")
        if named is None or named < NAMED:
            failed.append(f"documentation names {named} of the columns")
        csv = PUBLIC / name / f"{name}.csv"
        if not csv.is_file():
            failed.append("table not downloaded")
        elif tables.sha256(csv.read_bytes()) != t.get("sha256"):
            failed.append("the downloaded table differs from its frozen hash")
        part = ("held_out" if name in split["held_out"]
                else "development" if name in split["development"] else None)  # fmt: skip
        if part is None:
            failed.append("in neither part of the split")
        out.append({"kind": "table", "name": name, "part": part, "passes": not failed,
                    "failed": failed, "domain": t.get("domain"),
                    "outcome_type": t.get("outcome_type"), "rows": t.get("rows"),
                    "columns": t.get("columns"),
                    "year": str(t.get("published") or "")[:4] or None})  # fmt: skip
    return out


def check_topics() -> list[Json]:
    return [{"kind": "topic", "name": r["topic"], "table": r["table"], "passes": r["passes"],
             "failed": r["failed"]} for r in topics.topic_checks()]  # fmt: skip


def check_cases(verify: bool = False) -> list[Json]:
    out = []
    for case in plant.cases():
        failed: list[str] = []
        try:
            made = plant.make(case, 1)
            spec = made.spec
            if not spec.get("seal"):
                failed.append("no seal recorded")
            question = spec.get("question") or {}
            if "smallest" in question and not question.get("unit"):
                failed.append("smallest difference without a unit")
            if verify and spec.get("expect"):
                proved = truth.verify(made)
                if not proved.get("ok"):
                    failed.append("verify fails")
        except plant.CaseError as error:
            failed.append(str(error))
        except Exception as error:  # any other failure is the case's too, said in words
            failed.append(f"the case does not build: {type(error).__name__}: {error}")
        out.append({"kind": "case", "name": case, "passes": not failed, "failed": failed})
    return out


def diversity(rows: list[Json]) -> Json:
    """How the tables spread over domain, outcome type, size, columns and year, per part."""
    out: Json = {}
    for part in ("development", "held_out"):
        held = [r for r in rows if r["kind"] == "table" and r["part"] == part]
        out[part] = {
            "domain": Counter(r["domain"] or "not given" for r in held),
            "outcome_type": Counter(r["outcome_type"] for r in held),
            "rows": Counter(_band(r["rows"], (1_000, 10_000, 100_000)) for r in held),
            "columns": Counter(_band(r["columns"], (10, 30, 100)) for r in held),
            "year": Counter(
                _band(int(r["year"]) if r["year"] else None, (2000, 2015, 2022)) for r in held
            ),  # fmt: skip
        }
    return out


def _band(v: int | None, edges: tuple[int, ...]) -> str:
    if v is None:
        return "not given"
    for edge in edges:
        if v < edge:
            return f"under {edge}"
    return f"{edges[-1]} or more"


def run(verify: bool = False) -> Json:
    rows = check_tables() + check_topics() + check_cases(verify)
    count = {k: {"pass": sum(r["passes"] for r in rows if r["kind"] == k),
                 "fail": sum(not r["passes"] for r in rows if r["kind"] == k)}
             for k in ("table", "topic", "case")}  # fmt: skip
    return {"counts": count, "rows": rows, "diversity": diversity(rows)}


def markdown(made: Json) -> str:
    """The section "After the repairs" for ``plans/benchmark/input-audit.md``, written by code."""
    c = made["counts"]
    out = ["## After the repairs (made by `task bench -- audit-inputs`)", "",
           f"Tables: {c['table']['pass']} pass, {c['table']['fail']} fail. "
           f"Topics: {c['topic']['pass']} pass, {c['topic']['fail']} fail. "
           f"Cases: {c['case']['pass']} pass, {c['case']['fail']} fail.", "",
           "| kind | name | part | passes | why it fails |", "|---|---|---|---|---|"]  # fmt: skip
    for r in made["rows"]:
        out.append(
            f"| {r['kind']} | {r['name']} | {r.get('part') or r.get('table') or ''} | "
            f"{'yes' if r['passes'] else 'no'} | {'; '.join(r['failed'])} |"
        )
    out += [
        "",
        "How the tables differ:",
        "",
        "```",
        json.dumps(made["diversity"], ensure_ascii=False, indent=1),
        "```",
        "",
    ]
    return "\n".join(out)
