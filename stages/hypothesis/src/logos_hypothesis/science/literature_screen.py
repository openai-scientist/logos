"""Stage 5 - LITERATURE_SCREEN: keyword pre-filter, batched LLM screening, per-paper decisions."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from logos_engine import ServiceUnavailable

from logos_hypothesis.dataset_inputs import scope_terms, screen_scope
from logos_hypothesis.literature.models import RESEARCHER_PROVIDER
from logos_hypothesis.literature.novelty import extract_keywords
from logos_hypothesis.literature.providers.http import is_transient_error
from logos_hypothesis.literature.search import NO_CITATION_COUNTS
from logos_hypothesis.pipeline.contracts import Findings
from logos_hypothesis.pipeline.models import StageContext
from logos_hypothesis.science import literature_expand
from logos_hypothesis.science.base import (
    StageFailure,
    case_block,
    compact_json,
    gather_limited,
    request_json,
)
from logos_hypothesis.steps import SEARCH
from logos_hypothesis.storage.artifacts import utc_now

STAGE = 5
#: The reviewer reads the whole abstract: results and conclusions usually come last, so a cut
#: would judge relevance on the opening alone. Only an abnormally long text is cut, and the
#: decision says so.
MAX_ABSTRACT_CHARS = 5000
MAX_BATCH_CHARS = 80_000
MAX_BATCH_PAPERS = 40
MAX_MISSING_FRACTION = 0.2
MIN_KEYWORDS_FOR_STRICT = 3
#: The stricter keyword rule must leave this many papers per shortlist slot, else it is relaxed.
STRICT_PREFILTER_FLOOR = 3
SCREEN_RULES = [
    "Domain match",
    "Method relevance",
    "Cross-domain rejection",
    "Recency preference",
    "Quality floor",
]


def topic_keywords(topic: str, domains: tuple[str, ...]) -> list[str]:
    keywords = extract_keywords(topic)
    # A real run showed that "developer-status" matched none of 341 papers; its parts do.
    for word in list(keywords):
        for part in word.split("-") if "-" in word else ():
            if len(part) >= 3 and part not in keywords:
                keywords.append(part)
    for domain in domains:
        for part in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", domain.lower()):
            if len(part) >= 2 and part not in keywords:
                keywords.append(part)
    return keywords


def is_given(row: dict[str, Any]) -> bool:
    """True for a paper the researcher named in the case's references."""
    return any(r.get("provider") == RESEARCHER_PROVIDER for r in row.get("source_records") or [])


def has_abstract(row: dict[str, Any]) -> bool:
    """Cards are built from the abstract, so a paper without one cannot be read at stage 6."""
    return bool(str(row.get("abstract") or "").strip())


def keyword_overlap(blob: str, keywords: list[str]) -> int:
    """How many keywords occur in ``blob`` as whole words, plural allowed ("ml" does not match
    "html"; "benchmark" matches "benchmarks")."""
    return sum(1 for kw in keywords if re.search(rf"(?<!\w){re.escape(kw)}(?:s|es)?(?!\w)", blob))


def prefilter(
    candidates: list[dict[str, Any]], keywords: list[str], min_overlap: int | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split into ``(to_screen, prefiltered)``: papers without an abstract, and papers sharing too
    few keywords with the topic and domains, are not sent to the reviewer. A paper the researcher
    gave skips the keyword test.

    ``min_overlap`` defaults to 2 when there are at least 3 keywords, else 1."""
    if min_overlap is None:
        min_overlap = 2 if len(keywords) >= MIN_KEYWORDS_FOR_STRICT else 1
    to_screen: list[tuple[int, dict[str, Any]]] = []
    dropped: list[dict[str, Any]] = []
    for row in candidates:
        if not has_abstract(row):
            dropped.append(row)
            continue
        blob = f"{row.get('title', '')} {row.get('abstract', '')}".lower()
        overlap = keyword_overlap(blob, keywords)
        if overlap >= min_overlap or is_given(row):
            to_screen.append((overlap, row))
        else:
            dropped.append(row)
    to_screen.sort(key=lambda item: item[0], reverse=True)
    return [r for _, r in to_screen], dropped


def select_for_screening(
    candidates: list[dict[str, Any]], keywords: list[str], shortlist_cap: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """The pre-filter with its safety floor: when the stricter rule leaves fewer than
    ``STRICT_PREFILTER_FLOOR`` papers per shortlist slot, one match is enough for this run."""
    to_screen, dropped = prefilter(candidates, keywords)
    floor = STRICT_PREFILTER_FLOOR * shortlist_cap
    if len(keywords) >= MIN_KEYWORDS_FOR_STRICT and len(to_screen) < floor:
        to_screen, dropped = prefilter(candidates, keywords, min_overlap=1)
        return to_screen, dropped, [
            f"the keyword pre-filter needing 2 matches left fewer than {floor} papers; "
            "relaxed to 1 match"
        ]  # fmt: skip
    return to_screen, dropped, []


def make_batches(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group papers into prompt-sized batches so that none is silently truncated."""
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for row in rows:
        item = _prompt_view(row)
        length = len(compact_json(item))
        if current and (size + length > MAX_BATCH_CHARS or len(current) >= MAX_BATCH_PAPERS):
            batches.append(current)
            current, size = [], 0
        current.append(row)
        size += length
    if current:
        batches.append(current)
    return batches


def _abstract_cut(row: dict[str, Any]) -> bool:
    return len(str(row.get("abstract") or "")) > MAX_ABSTRACT_CHARS


def citations_known(row: dict[str, Any]) -> bool:
    """False when only sources without citation counts (arXiv, or the researcher's own reference)
    found the paper."""
    records = row.get("source_records") or []
    counting = [r for r in records if r.get("provider") != RESEARCHER_PROVIDER]
    return not records or any(r.get("provider") not in NO_CITATION_COUNTS for r in counting)


def _prompt_view(row: dict[str, Any]) -> dict[str, Any]:
    abstract = str(row.get("abstract") or "")
    if _abstract_cut(row):
        abstract = abstract[:MAX_ABSTRACT_CHARS] + "..."
    view = {
        "paper_id": row["paper_id"],
        "title": row.get("title", ""),
        "year": row.get("year") or None,
        "venue": row.get("venue") or None,
        # null, not 0, when no source counts citations: a 0 reads as "nobody cites it".
        "citation_count": row.get("citation_count", 0) if citations_known(row) else None,
        "abstract": abstract or None,
    }
    if is_given(row):
        view["given_by_researcher"] = True
    return view


def check_screen_batch(data: Any, expected: set[str]) -> Findings:
    f = Findings()
    entries = data.get("screened") if isinstance(data, dict) else None
    if not f.require(isinstance(entries, list), "the answer needs a 'screened' list"):
        return f
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        if not f.require(isinstance(entry, dict), f"screened[{i}] must be an object"):
            continue
        pid = entry.get("paper_id")
        if pid not in expected:
            f.warn(f"screened[{i}] has unknown paper_id {pid!r}")
            continue
        seen.add(str(pid))
        f.require(
            entry.get("decision") in ("keep", "reject"), f"{pid}: decision must be keep or reject"
        )
        for key in ("relevance_score", "quality_score"):
            value = entry.get(key)
            f.require(
                isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1,
                f"{pid}: {key} must be a number in [0, 1]",
            )
        f.require(
            isinstance(entry.get("reason"), str) and entry["reason"].strip(),
            f"{pid}: reason is required",
        )
    missing = sorted(expected - seen)
    if len(missing) > MAX_MISSING_FRACTION * len(expected):
        f.error(f"{len(missing)} of {len(expected)} papers were not screened: {missing[:5]}...")
    elif missing:
        f.warn(f"{len(missing)} papers were not scored")
    return f


def _batch_name(batch: list[dict[str, Any]]) -> str:
    """Partial-result file of a batch, keyed by its papers (another batch never reuses it)."""
    ids = "\n".join(str(r["paper_id"]) for r in batch)
    return f"batch-{hashlib.sha256(ids.encode('utf-8')).hexdigest()[:16]}.json"


async def _screen_batch(
    ctx: StageContext, batch: list[dict[str, Any]], index: int
) -> dict[str, dict[str, Any]]:
    """Scores of one batch; a batch already scored in this attempt (before a pause) is reused."""
    name = _batch_name(batch)
    cached = ctx.artifacts.read_partial(STAGE, ctx.attempt, name)
    if isinstance(cached, dict):
        return cached
    scored = await _request_batch(ctx, batch, index)
    ctx.artifacts.write_partial(STAGE, ctx.attempt, name, scored)
    return scored


def _scope(ctx: StageContext) -> str | None:
    ds = ctx.dataset
    return screen_scope(ds.card, ds.brief) if ds is not None else None


async def _request_batch(
    ctx: StageContext, batch: list[dict[str, Any]], index: int
) -> dict[str, dict[str, Any]]:
    settings = ctx.settings
    prompt = ctx.prompts.render(
        "literature_screen",
        topic=ctx.topic,
        case_block=case_block(ctx),
        domains=", ".join(ctx.domains) or "general",
        min_relevance=settings.min_relevance,
        min_quality=settings.min_quality,
        dataset_rubric=ctx.prompts.dataset_rubric(_scope(ctx)),
        candidates_json=compact_json([_prompt_view(r) for r in batch]),
    )
    expected = {str(r["paper_id"]) for r in batch}
    data, _ = await request_json(
        ctx,
        prompt,
        label=f"literature_screen batch {index + 1}",
        validate=lambda d: check_screen_batch(d, expected),
    )
    return {str(e["paper_id"]): e for e in data["screened"] if str(e.get("paper_id")) in expected}


def _decision(
    row: dict[str, Any], screened: dict[str, Any] | None, min_rel: float, min_qual: float
) -> dict[str, Any]:
    base = {
        "paper_id": row["paper_id"],
        "title": row.get("title", ""),
        "year": row.get("year") or None,
        "venue": row.get("venue") or None,
        "relevance_score": None,
        "quality_score": None,
        "false_friend": None,
    }
    if screened is None:
        return {
            **base,
            "decision": "unscored",
            "reason": "not scored by the reviewer model; excluded",
        }
    rel = round(float(screened["relevance_score"]), 3)
    qual = round(float(screened["quality_score"]), 3)
    reason = str(screened["reason"]).strip()
    kept = screened["decision"] == "keep" and rel >= min_rel and qual >= min_qual
    if screened["decision"] == "keep" and not kept:
        reason += f" (below thresholds: relevance {rel} / quality {qual})"
    decision = {
        **base,
        "decision": "kept" if kept else "rejected",
        "relevance_score": rel,
        "quality_score": qual,
        "reason": reason,
        "false_friend": screened.get("false_friend") or None,
    }
    if _abstract_cut(row):
        decision["abstract_cut_at"] = MAX_ABSTRACT_CHARS
    return decision


def _prefiltered(row: dict[str, Any]) -> dict[str, Any]:
    reason = (
        "no keyword overlap with the topic or domains; not sent to the reviewer"
        if has_abstract(row)
        else "no abstract, so no evidence card can be built from it; not sent to the reviewer"
    )
    return {
        "paper_id": str(row["paper_id"]), "title": row.get("title", ""),
        "year": row.get("year") or None, "venue": row.get("venue") or None,
        "relevance_score": None, "quality_score": None, "false_friend": None,
        "decision": "prefiltered", "reason": reason,
    }  # fmt: skip


def _keep_given(
    candidates: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    shortlist: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Shortlist rows for papers the researcher named that the reviewer would leave out: the
    researcher's choice wins, the reviewer's view stays in the reason. They do not count against
    ``max_shortlist``. A paper without an abstract stays out (no card can be built)."""
    rows = {str(r["paper_id"]): r for r in candidates if is_given(r)}
    kept_ids = {str(r["paper_id"]) for r in shortlist}
    added: list[dict[str, Any]] = []
    for decision in decisions:
        pid = decision["paper_id"]
        row = rows.get(pid)
        if row is None:
            continue
        if decision["decision"] == "kept":
            if pid in kept_ids:
                for entry in shortlist:
                    if str(entry["paper_id"]) == pid:
                        entry["given_by_researcher"] = True
            continue
        # An unscored paper has no scores to show, so it keeps its decision (a warning names it).
        if decision["decision"] not in ("rejected", "below_cutoff"):
            continue
        reason = (
            "named by the researcher; the reviewer would leave it out "
            f"({decision['decision']}): {decision['reason']}"
        )
        decision["decision"] = "kept"
        decision["reason"] = reason
        added.append(
            {
                **row,
                "relevance_score": decision["relevance_score"],
                "quality_score": decision["quality_score"],
                "keep_reason": reason,
                "given_by_researcher": True,
            }
        )
    return added


def _given_outcomes(candidates: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> list[str]:
    """Mark the decisions on papers the researcher named, and say why each one left out is out."""
    given = {str(r["paper_id"]) for r in candidates if is_given(r)}
    notes: list[str] = []
    for decision in decisions:
        if decision["paper_id"] not in given:
            continue
        decision["given_by_researcher"] = True
        if decision["decision"] != "kept":
            notes.append(
                f"reference {decision['title']!r} (named by the researcher) is not on the "
                f"shortlist ({decision['decision']}): {decision['reason']}"
            )
    return notes


def _cut_reason(reason: str, cap: int) -> str:
    return f"{reason} (cleared both bars but ranked below the {cap} best-scored papers kept)"


async def _score_rows(
    ctx: StageContext,
    to_screen: list[dict[str, Any]],
    dropped: list[dict[str, Any]],
    *,
    candidates: int,
    first_batch: int = 0,
    phase: str = "",
) -> tuple[dict[str, dict[str, Any]], int]:
    """Screen ``to_screen`` in batches: ``(scores by paper id, number of batches)``.

    ``first_batch`` numbers the batches after those of an earlier pass (for the call logs)."""
    settings = ctx.settings
    no_abstract = sum(1 for r in dropped if not has_abstract(r))
    batches = make_batches(to_screen)
    await ctx.progress(
        "screen_plan",
        candidates=candidates,
        to_screen=len(to_screen),
        batches=len(batches),
        no_abstract=no_abstract,
        prefiltered=[_prefiltered(r) for r in dropped],
        rules=SCREEN_RULES,
        min_relevance=settings.min_relevance,
        min_quality=settings.min_quality,
        **({"phase": phase} if phase else {}),
    )
    done = 0

    async def screen(index: int, batch: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        nonlocal done
        scored = await _screen_batch(ctx, batch, first_batch + index)
        done += 1
        # Decisions against the bars; whether a paper makes the capped shortlist is only known
        # once every batch is in, so kept papers are announced with the shortlist.
        bars = (settings.min_relevance, settings.min_quality)
        rows = [_decision(r, scored.get(str(r["paper_id"])), *bars) for r in batch]
        await ctx.progress("screen_batch", index=done, total=len(batches), decisions=rows)
        return scored

    results = await gather_limited(
        [lambda i=i, b=b: screen(i, b) for i, b in enumerate(batches)],
        ctx.settings.concurrency,
    )
    scored: dict[str, dict[str, Any]] = {}
    for result in results:
        scored.update(result)
    return scored, len(batches)


def _rank(
    ctx: StageContext,
    candidates: list[dict[str, Any]],
    dropped: list[dict[str, Any]],
    scored: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(decisions, shortlist)``: one decision per candidate; the papers that cleared both bars,
    best first (not yet cut to ``max_shortlist``)."""
    settings = ctx.settings
    decisions: list[dict[str, Any]] = []
    shortlist: list[dict[str, Any]] = []
    dropped_ids = {str(r["paper_id"]) for r in dropped}
    for row in candidates:
        pid = str(row["paper_id"])
        if pid in dropped_ids:
            decisions.append(_prefiltered(row))
            continue
        decision = _decision(row, scored.get(pid), settings.min_relevance, settings.min_quality)
        decisions.append(decision)
        if decision["decision"] == "kept":
            shortlist.append(
                {
                    **row,
                    "relevance_score": decision["relevance_score"],
                    "quality_score": decision["quality_score"],
                    "keep_reason": decision["reason"],
                }
            )
    shortlist.sort(key=lambda r: (r["relevance_score"], r["quality_score"]), reverse=True)
    return decisions, shortlist


async def run(ctx: StageContext) -> list[str]:
    # Rows a previous try added through the expansion are not first candidates.
    candidates = [
        r
        for r in ctx.artifacts.read_jsonl(4, "candidates.jsonl")
        if not r.get(literature_expand.MARK)
    ]
    originals = candidates
    settings = ctx.settings
    # A dataset run also matches the survey and the question's concepts: a real run dropped the
    # papers on this very survey because they shared one word with the question.
    terms = scope_terms(ctx.dataset.card, ctx.dataset.brief) if ctx.dataset is not None else ""
    keywords = topic_keywords(f"{ctx.topic} {terms}", ctx.domains)
    to_screen, dropped, warnings = select_for_screening(
        candidates, keywords, settings.max_shortlist
    )
    bypassed = False
    # Nothing overlaps (a paper the researcher gave always passes): let the reviewer model judge
    # every paper it can read.
    if not any(not is_given(r) for r in to_screen):
        to_screen = [r for r in candidates if has_abstract(r)]
        dropped = [r for r in candidates if not has_abstract(r)]
        bypassed = True

    scored, batch_count = await _score_rows(ctx, to_screen, dropped, candidates=len(candidates))

    if settings.literature_expand != "off":
        _, first_shortlist = _rank(ctx, candidates, dropped, scored)
        new_rows, expansion = await literature_expand.expand(ctx, candidates, first_shortlist)
        literature_expand.publish(ctx, originals, new_rows, expansion)
        if new_rows:
            fresh_screen, fresh_dropped = prefilter(new_rows, keywords)
            more, more_batches = await _score_rows(
                ctx,
                fresh_screen,
                fresh_dropped,
                candidates=len(new_rows),
                first_batch=batch_count,
                phase="expansion",
            )
            scored.update(more)
            batch_count += more_batches
            candidates = [*candidates, *new_rows]
            dropped = [*dropped, *fresh_dropped]
        if expansion["gaps"]:
            warnings.append(
                f"expansion gaps: {len(expansion['gaps'])} (first: {expansion['gaps'][0]})"
            )
    no_abstract = sum(1 for r in dropped if not has_abstract(r))
    dropped_ids = {str(r["paper_id"]) for r in dropped}

    decisions, shortlist = _rank(ctx, candidates, dropped, scored)
    cap = settings.max_shortlist
    if cap and len(shortlist) > cap:
        cut_ids = {str(r["paper_id"]) for r in shortlist[cap:]}
        shortlist = shortlist[:cap]
        for decision in decisions:
            if decision["paper_id"] in cut_ids:
                decision["decision"] = "below_cutoff"
                decision["reason"] = _cut_reason(decision["reason"], cap)

    shortlist += _keep_given(candidates, decisions, shortlist)
    warnings += _given_outcomes(candidates, decisions)

    counts = {
        "candidates": len(candidates),
        "kept": len(shortlist),
        "rejected": sum(1 for d in decisions if d["decision"] == "rejected"),
        "below_cutoff": sum(1 for d in decisions if d["decision"] == "below_cutoff"),
        "unscored": sum(1 for d in decisions if d["decision"] == "unscored"),
        "prefiltered": len(dropped_ids),
    }
    review = {
        "schema_version": 1,
        "rules": SCREEN_RULES,
        # Which relevance scale the reviewer used: the topic's question, or a dataset's constructs.
        "rubric": "dataset" if ctx.dataset is not None else "topic",
        "thresholds": {
            "min_relevance": settings.min_relevance,
            "min_quality": settings.min_quality,
            "max_shortlist": cap,
        },
        # What the reviewer model was shown of each paper.
        "reviewer_view": {
            "fields": [
                "title",
                "year",
                "venue",
                "citation_count",
                "abstract",
                "given_by_researcher",
            ],
            "abstract_max_chars": MAX_ABSTRACT_CHARS,
        },
        "summary": counts,
        "decisions": decisions,
        "human_review": None,
    }
    ctx.artifacts.write_jsonl(STAGE, "shortlist.jsonl", shortlist)
    ctx.artifacts.write_json(STAGE, "review.json", review)
    ctx.artifacts.write_json(
        STAGE,
        "screen_meta.json",
        {
            "schema_version": 1,
            "outcome": "shortlist" if shortlist else "empty_shortlist",
            **counts,
            "batches": batch_count,
            "keywords": keywords,
            "prefilter_bypassed": bypassed,
            "no_abstract": no_abstract,
            "generated_at": utc_now(),
        },
    )
    if not shortlist:
        raise _no_shortlist_error(ctx, len(candidates))
    if counts["unscored"]:
        warnings.append(
            f"{counts['unscored']} papers were not scored by the reviewer and were excluded"
        )
    return warnings


#: Papers from the working sources above which a source outage no longer explains an empty
#: shortlist. Live: Semantic Scholar was rate limited while OpenAlex and arXiv returned 284 papers;
#: the run waited and searched again seven times, about 80k tokens each, and kept 0 every time.
MIN_PAPERS_WITHOUT_DOWN_SOURCES = 50


def _no_shortlist_error(ctx: StageContext, candidates: int) -> Exception:
    """Why screening kept nothing. Sources that returned nothing for transient reasons (rate limit,
    open circuit breaker, 5xx, timeout) are an outage when the working sources returned too little
    to screen: the run waits and resumes. Otherwise the step fails."""
    down, working = _sources_down(ctx)
    if down and working < MIN_PAPERS_WITHOUT_DOWN_SOURCES:
        # Live: OpenAlex hit its daily limit and only off-topic arXiv papers came back. A new
        # search strategy cannot help; the source has to come back.
        message = (
            f"screening kept 0 of {candidates} papers, and these sources returned "
            f"nothing: {'; '.join(down)}. Retry when they are back; changing the search "
            "strategy will not help"
        )
        if all(is_transient_error(d) for d in down):
            # The outage is in the search's record: the resume searches again, then screens.
            return ServiceUnavailable(message, rerun_from=SEARCH)
        return StageFailure("SOURCES_UNAVAILABLE", message)
    also = f" ({'; '.join(down)} returned nothing)" if down else ""
    return StageFailure(
        "EMPTY_SHORTLIST",
        f"screening kept 0 of {candidates} papers{also}; refine the search strategy",
    )


def _sources_down(ctx: StageContext) -> tuple[list[str], int]:
    """Sources of the collected literature that failed every request, with their first error,
    and the number of papers the other sources returned."""
    try:
        per_source = ctx.artifacts.read_json(STAGE - 1, "search_meta.json").get("per_source") or {}
    except (OSError, ValueError, AttributeError):
        return [], 0
    down, working = [], 0
    for name, stats in sorted(per_source.items()):
        if not isinstance(stats, dict):
            continue
        if (
            not stats.get("papers")
            and stats.get("errors")
            and len(stats["errors"]) >= stats.get("requests", 0)
        ):
            down.append(f"{name} ({stats['errors'][0]})")
        else:
            working += int(stats.get("papers") or 0)
    return down, working
