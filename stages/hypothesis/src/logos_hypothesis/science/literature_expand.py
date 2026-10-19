"""Stage 5, second look: widen the corpus by code after the first screen.

``snowball`` reads the references and the citing works of the best shortlisted papers;
``snowball_requery`` also asks the model for a few new queries. The new papers are screened by
the caller with the same screen call. Nothing here makes a decision about relevance.
"""

from __future__ import annotations

import re
from typing import Any

from logos_hypothesis.literature.citations import papers_to_bibtex
from logos_hypothesis.literature.dedup import assign_unique_cite_keys, deduplicate
from logos_hypothesis.literature.models import (
    Paper,
    SearchReport,
    normalise_arxiv_id,
    normalise_doi,
    normalise_title,
)
from logos_hypothesis.pipeline.contracts import Findings
from logos_hypothesis.pipeline.models import StageContext
from logos_hypothesis.science.base import StageFailure, compact_json, request_json

#: Shortlisted papers (best first) whose links are followed.
SNOWBALL_SEEDS = 8
#: References and citing works read per seed.
PER_SEED = 25
MAX_NEW_CANDIDATES = 150
MAX_REQUERIES = 4
MAX_QUERY_CHARS = 200
#: Marks a candidate row added here, so a repeated pass starts from the first candidates again.
MARK = "expansion"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def _query_key(query: str) -> str:
    return " ".join(query.lower().split())


def check_requery(data: Any, earlier: set[str]) -> Findings:
    """The new queries: a short list of non-empty, distinct queries that are not old ones."""
    f = Findings()
    queries = data.get("queries") if isinstance(data, dict) else None
    if not f.require(isinstance(queries, list) and queries, "the answer needs a 'queries' list"):
        return f
    f.require(len(queries) <= MAX_REQUERIES, f"at most {MAX_REQUERIES} queries are allowed")
    seen = set(earlier)
    for i, query in enumerate(queries):
        if not f.require(
            isinstance(query, str) and query.strip(), f"queries[{i}] must be a non-empty string"
        ):
            continue
        f.require(len(query) <= MAX_QUERY_CHARS, f"queries[{i}] is over {MAX_QUERY_CHARS} chars")
        key = _query_key(query)
        f.require(key not in seen, f"queries[{i}] repeats an earlier query: {query!r}")
        seen.add(key)
    return f


def _view(row: dict[str, Any]) -> dict[str, str]:
    abstract = str(row.get("abstract") or "").strip()
    return {
        "title": str(row.get("title") or ""),
        "abstract_start": _SENTENCE_END.split(abstract, maxsplit=1)[0][:300],
    }


async def new_queries(
    ctx: StageContext, shortlist: list[dict[str, Any]], earlier: list[str]
) -> list[str]:
    """One model call: up to ``MAX_REQUERIES`` queries that the first search did not run."""
    known = {_query_key(q) for q in earlier}
    prompt = ctx.prompts.render(
        "search_requery",
        topic=ctx.topic,
        queries_json=compact_json(earlier),
        papers_json=compact_json([_view(r) for r in shortlist]),
    )
    data, _ = await request_json(
        ctx,
        prompt,
        label="search_requery",
        validate=lambda d: check_requery(d, known),
    )
    return [q.strip() for q in data["queries"]]


def _keys(paper: Paper) -> tuple[str, ...]:
    return tuple(
        k
        for k in (
            f"doi:{normalise_doi(paper.doi)}" if paper.doi else "",
            f"arxiv:{normalise_arxiv_id(paper.arxiv_id)}" if paper.arxiv_id else "",
            f"title:{normalise_title(paper.title)}" if paper.title.strip() else "",
        )
        if k
    )


def _earlier_queries(ctx: StageContext) -> tuple[list[str], int]:
    """Every query the first search ran, and its year floor."""
    year_min = 0
    try:
        year_min = int(ctx.artifacts.read_json(3, "queries.json").get("year_min") or 0)
        used = ctx.artifacts.read_json(4, "search_meta.json").get("queries_used") or []
    except (OSError, ValueError, AttributeError):
        used = []
    return [str(q["text"]) for q in used if isinstance(q, dict) and q.get("text")], year_min


async def expand(
    ctx: StageContext, candidates: list[dict[str, Any]], shortlist: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """New candidate rows (marked, deduplicated against ``candidates``, at most
    ``MAX_NEW_CANDIDATES``) and the record of what was done.

    ``shortlist`` is the first screen's kept papers, best first. A provider that fails is a gap in
    the record; the run goes on."""
    mode = ctx.settings.literature_expand
    gaps: list[str] = []
    meta: dict[str, Any] = {"mode": mode, "seeds": [], "seeds_skipped": [], "gaps": gaps}
    if not shortlist:
        gaps.append("no shortlisted paper to expand from")
        return [], meta
    seeds = [Paper.from_dict(r) for r in shortlist[:SNOWBALL_SEEDS]]
    meta["seeds"] = [s.paper_id for s in seeds]
    found: list[Paper] = []
    origin: dict[str, str] = {}  # paper key -> how it was found

    def take(report: SearchReport, how: str) -> None:
        gaps.extend(report.errors)
        for paper in report.papers:
            found.append(paper)
            for key in _keys(paper):
                origin.setdefault(key, how)

    await ctx.progress("expand_plan", mode=mode, seeds=meta["seeds"])
    await ctx.safe_point()
    follow_links = getattr(ctx.literature, "expand", None)
    if follow_links is None:
        gaps.append("the literature source cannot follow citation links")
    else:
        report = await follow_links(seeds, per_seed=PER_SEED)
        meta["seeds_skipped"] = list(report.skipped)
        meta["snowball_raw"] = report.raw_count
        take(report, "snowball")

    meta["requery_queries"] = []
    if mode == "snowball_requery":
        earlier, year_min = _earlier_queries(ctx)
        await ctx.safe_point()
        try:
            queries = await new_queries(ctx, shortlist, earlier)
        except StageFailure as exc:
            gaps.append(f"requery: {exc.message}")
            queries = []
        meta["requery_queries"] = queries
        if queries:
            report = await ctx.literature.search(
                queries, limit=ctx.settings.literature_max_results_per_query, year_min=year_min
            )
            meta["requery_raw"] = report.raw_count
            take(report, "requery")

    known: set[str] = set()
    for row in candidates:
        known.update(_keys(Paper.from_dict(row)))
    unique, _ = deduplicate(found)
    fresh = [p for p in unique if not known.intersection(_keys(p))]
    fresh.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
    meta["new_unique"] = len(fresh)
    meta["capped"] = len(fresh) > MAX_NEW_CANDIDATES
    fresh = assign_unique_cite_keys(
        fresh[:MAX_NEW_CANDIDATES], taken=[Paper.from_dict(r).cite_key for r in candidates]
    )
    per_source: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for paper in fresh:
        for name in paper.providers:
            per_source[name] = per_source.get(name, 0) + 1
        how = next((origin[k] for k in _keys(paper) if k in origin), "snowball")
        rows.append({**paper.to_dict(), MARK: how})
    meta["new_candidates"] = len(rows)
    meta["new_candidates_per_source"] = per_source
    return rows, meta


def publish(
    ctx: StageContext,
    originals: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> None:
    """Add the new papers to the collected candidates (stage 4) and record the expansion in
    ``search_meta.json``, so the shortlist stays a subset of the candidates."""
    art = ctx.artifacts
    every = [*originals, *new_rows]
    art.write_jsonl(4, "candidates.jsonl", every)
    art.write_text(4, "references.bib", papers_to_bibtex([Paper.from_dict(r) for r in every]))
    search_meta = art.read_json(4, "search_meta.json")
    search_meta["expansion"] = meta
    art.write_json(4, "search_meta.json", search_meta)
