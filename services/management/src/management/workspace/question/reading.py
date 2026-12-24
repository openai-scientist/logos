"""How the platform reads the results of a question Workspace, and the files a person takes away."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from sqlalchemy import select

from management.workspace import result_files
from management.workspace.models import StudyRecord, Workspace
from management.workspace.question import results, store
from management.workspace.record import Actor, record_item, study_reads


async def gathered(
    app_state, workspace: Workspace, actor: Actor, wait: float | None = None
) -> dict[str, Any]:
    """``{phases, overview}``: light enough to make at once, so ``wait`` is not needed."""
    from logos_question import data_view

    async with study_reads(app_state, workspace.id) as db:
        source = await store.draft_data_source(db, workspace)
    readiness = await store.readiness_of(app_state, source, actor)
    async with study_reads(app_state, workspace.id) as db:
        record = await store.load(db, workspace)
        found = await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace.id)
            .order_by(StudyRecord.seq)
        )
        rows = [record_item(r) for r in found]
    data = data_view.read(record, readiness, record.facts)
    return await asyncio.to_thread(results.results, record, data, rows)


async def analysed(app_state, workspace: Workspace, actor: Actor, key: str) -> dict | None:
    made = await gathered(app_state, workspace, actor)
    return next((a for a in made["overview"]["analyses"] if a["key"] == key), None)


def _rows(made: dict[str, Any], key: str) -> list[dict[str, Any]]:
    return next((a["rows"] for a in made["overview"]["analyses"] if a["key"] == key), [])


def _keys(papers: list[dict[str, Any]]) -> dict[str, str]:
    """paper id -> a citation key, unique among them: author, year, then letters when two meet."""
    out: dict[str, str] = {}
    used: set[str] = set()
    for p in papers:
        first = (p.get("authors") or "anon").split(";")[0].split()[-1:] or ["anon"]
        word = "".join(c for c in first[0].lower() if c.isalnum()) or "anon"
        base = f"{word}{p.get('year') or ''}"
        key, n = base, 0
        while key in used:
            n += 1
            key = f"{base}{chr(96 + n) if n < 27 else n}"
        used.add(key)
        out[p["id"]] = key
    return out


def _bib(made: dict[str, Any]) -> bytes:
    out = []
    papers = _rows(made, "papers")
    keys = _keys(papers)
    for p in papers:
        kind = "article" if (p.get("type") or "").endswith("article") else "misc"
        fields = {"title": p["title"], "author": " and ".join(
            a.strip() for a in (p.get("authors") or "").split(";") if a.strip()),
                  "year": p.get("year"), "doi": p.get("doi"),
                  "note": f"LOGOS {p['id']}; {p.get('status')}"}  # fmt: skip
        body = ",\n".join(f"  {k} = {{{str(v).replace('{', '(').replace('}', ')')}}}"
                          for k, v in fields.items() if v)  # fmt: skip
        out.append(f"@{kind}{{{keys[p['id']]},\n{body}\n}}\n")
    return "\n".join(out).encode()


def _ris(made: dict[str, Any]) -> bytes:
    out = []
    papers = _rows(made, "papers")
    keys = _keys(papers)
    for p in papers:
        kind = "JOUR" if (p.get("type") or "").endswith("article") else "GEN"
        lines = [f"TY  - {kind}", f"TI  - {p['title']}", f"ID  - {keys[p['id']]}"]
        lines += [f"AU  - {a.strip()}" for a in (p.get("authors") or "").split(";") if a.strip()]
        lines += [f"PY  - {p['year']}"] if p.get("year") else []
        lines += [f"DO  - {p['doi']}"] if p.get("doi") else []
        lines += [f"AB  - {p['abstract']}"] if p.get("abstract") else []
        lines += [f"N1  - LOGOS {p['id']}; {p.get('status')}", "ER  - ", ""]
        out.append("\n".join(lines))
    return "\n".join(out).encode()


def _part(made: dict[str, Any], phase: str, key: str) -> Any:
    parts = next((p["parts"] for p in made["phases"] if p["key"] == phase), [])
    return next((x["data"] for x in parts if x["key"] == key), None)


def _introduction(made: dict[str, Any]) -> list[str]:
    """A paragraph on what the literature holds, each study cited by its key in references.bib:
    written by code from the analyses, for a reader to start from."""
    papers = _rows(made, "papers")
    keys = _keys(papers)
    by_doi = {(p.get("doi") or "").lower(): p for p in papers if p.get("doi")}
    by_title = {(p.get("title") or "").lower(): p for p in papers}
    flow = {r["stage"]: r["count"] for r in _rows(made, "search_flow")}
    queries = {r["query"] for r in _rows(made, "searches") if r.get("query")}
    sources = sorted({r["source"] for r in _rows(made, "searches") if r.get("source")})
    said = [f"The review ran {len(queries)} queries on {', '.join(sources) or 'no source'} and "
            f"found {flow.get('found', 0)} papers; {flow.get('screened', 0)} were screened and "
            f"{flow.get('included', 0)} kept."]  # fmt: skip
    for r in _rows(made, "evidence_matrix"):
        paper = by_doi.get((r.get("doi") or "").lower()) or by_title.get(
            (r.get("title") or "").lower()
        )
        cite = f" [@{keys[paper['id']]}]" if paper else ""
        said.append(
            f"{r.get('title')}{cite} reports {r.get('direction') or 'no direction'} on "
            f'"{r.get("claim")}" ({r.get("design") or "design not stated"}; risk of bias '
            f'{r.get("risk_of_bias") or "not appraised"}): "{r.get("quote")}".'
        )
    if not _rows(made, "evidence_matrix"):
        said.append("No finding was taken from a kept study: the question rests on no screened "
                    "evidence yet.")  # fmt: skip
    missed = [r["title"] for r in _rows(made, "expected_studies") if not r["in_the_review"]]
    if missed:
        said.append("The independent reviewer expected these studies, which the review does not "
                    "hold: " + "; ".join(missed) + ".")  # fmt: skip
    return [" ".join(said)]


def _report(made: dict[str, Any]) -> bytes:
    o = made["overview"] or {}
    design = [f"- {x.get('statement') or x['hypothesis']}: "
              f"{json.dumps(x['test'], ensure_ascii=False)}"
              for x in (o.get("next") or {}).get("for_design", [])]  # fmt: skip
    use = o.get("use") or {}
    missing = [f"- {m}" for x in use.get("levels") or [] for m in x["missing"]]
    return result_files.report_md(
        made, ("What design must settle", design), ("What holds it back", missing),
        lead=(("Introduction: what the literature holds", _introduction(made)),),
    )  # fmt: skip


#: what a preregistration states of each hypothesis, in its order
PREREGISTERED = ("id", "statement", "form", "direction", "refuted_if", "sesoi", "sesoi_metric",
                 "sesoi_source", "sesoi_source_text", "quantity", "rows", "supports", "refutes",
                 "undecided", "decision", "against", "confirm_on", "look", "looked", "rival",
                 "rival_prediction", "mechanism", "theory", "expected", "expected_low",
                 "expected_high", "expected_run", "expected_caveat", "uncertainty", "claim_kind",
                 "level", "outcome", "population", "contrast", "answered_when", "rivals",
                 "confounders", "for_design_basis")  # fmt: skip


def _preregistration(made: dict[str, Any]) -> bytes:
    o = made["overview"] or {}
    head = o.get("headline") or {}
    return result_files.json_bytes({
        "question": head.get("question"), "why_it_matters": head.get("why_it_matters"),
        "ceiling": head.get("ceiling"), "decides": head.get("decides"),
        "data_version": head.get("data_version"),
        "hypotheses": [{k: h.get(k) for k in PREREGISTERED} | {"main": h.get("main")}
                       for h in _rows(made, "hypotheses")],
        "stated_after_looking": [h["id"] for h in _rows(made, "hypotheses")
                                 if h.get("look") == "after"],
    })  # fmt: skip


MAKERS = {
    "report.md": _report,
    "analyses.xlsx": result_files.analyses_xlsx,
    "papers.csv": lambda m: result_files.table(_rows(m, "papers")),
    "references.bib": _bib,
    "references.ris": _ris,
    "search_log.json": lambda m: result_files.json_bytes(_part(m, "literature", "searches")),
    "evidence_matrix.csv": lambda m: result_files.table(_rows(m, "evidence_matrix")),
    "hypotheses.json": _preregistration,
    "handoff.json": lambda m: result_files.json_bytes(_part(m, "handoff", "document")),
    "timeline.csv": result_files.timeline_csv,
    "results.json": result_files.json_bytes,
}


async def filed(
    app_state, workspace: Workspace, actor: Actor, name: str, made: dict[str, Any]
) -> bytes | None:
    if name not in results.FILES or not made.get("overview"):
        return None
    if name == "package.zip":
        return await asyncio.to_thread(result_files.package, made, MAKERS, {})
    return await asyncio.to_thread(MAKERS[name], made)
