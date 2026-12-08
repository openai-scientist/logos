"""Live content events for the Run Studio scenes.

Emits ``logos_contract.activity.hypothesis`` payloads alongside the harness progress events so the
frontend can render the rich Search, Screen, Read, Synthesize, and Hypothesize scenes live.
Every helper uses ``check=False`` and never raises into stage logic.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from logos_contract.base import HYPOTHESIS_HYPOTHESES

ENGINE_KEY = HYPOTHESIS_HYPOTHESES.split(".")[0]

_SOURCE_NAMES: dict[str, str] = {
    "arxiv": "arXiv",
    "crossref": "Crossref",
    "openalex": "OpenAlex",
    "semantic_scholar": "Semantic Scholar",
    "s2": "Semantic Scholar",
    "pubmed": "PubMed",
    "europe_pmc": "Europe PMC",
    "researcher": "Researcher references",
}


def _emit(ctx: Any, kind: str, payload: dict[str, Any], summary: str | None = None) -> None:
    if ctx is None or not hasattr(ctx, "emit"):
        return
    try:
        ctx.emit(f"{ENGINE_KEY}.{kind}", payload, summary=summary, check=False)
    except Exception:  # noqa: BLE001 - UI telemetry must never break a stage run
        return


def _source_name(source_id: str) -> str:
    return _SOURCE_NAMES.get(source_id, source_id.replace("_", " ").title())


def _citation(record: Any) -> str:
    authors = getattr(record, "authors", None)
    if authors is None and isinstance(record, dict):
        authors = record.get("authors")
    year = getattr(record, "year", None)
    if year is None and isinstance(record, dict):
        year = record.get("year")
    title = getattr(record, "title", None)
    if title is None and isinstance(record, dict):
        title = record.get("title")
    first = ""
    if isinstance(authors, list) and authors:
        raw = str(authors[0]).strip()
        parts = raw.split(",")
        first = parts[0].strip() if len(parts) > 1 else raw.split()[-1]
        if len(authors) > 1:
            first = f"{first} et al."
    if first and year:
        return f"{first}, {year}"
    if first:
        return first
    if title:
        short = str(title).strip()
        return short[:52] + ("…" if len(short) > 52 else "")
    return str(
        getattr(record, "record_id", None)
        or (record.get("record_id") if isinstance(record, dict) else "Paper")
    )


def citation(record: Any) -> str:
    """The short citation of a record ("Smith et al., 2020"), else its clipped title."""
    return _citation(record)


def _clip(text: str, limit: int = 120) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else f"{clean[: limit - 1].rstrip()}…"


# -- Search (stages 03-04) -----------------------------------------------------------------------


def emit_protocol(ctx: Any, protocol: dict[str, Any]) -> None:
    """Emit the stored protocol version as written, so the studio shows the real plan (also while
    the researcher is asked to lock it). Sent again with ``locked`` once it is locked."""
    peco = protocol.get("peco") or {}

    def concepts(side: str) -> list[dict[str, Any]]:
        return [
            {
                "key": str(item.get("key") or ""),
                "label": str(item.get("label") or ""),
                "columns": [str(c) for c in item.get("columns") or []],
                "terms": [str(t) for t in item.get("terms") or []],
            }
            for item in protocol.get(side) or []
            if isinstance(item, dict)
        ]

    payload: dict[str, Any] = {
        "key": "protocol",
        "scope": "stage-03",
        "version": int(protocol.get("version") or 1),
        "locked": bool(protocol.get("locked")),
        "question": str(protocol.get("question") or ""),
        "kind_of_person": str(peco.get("kind_of_person") or peco.get("population") or ""),
        "stratum": str(peco.get("stratum") or ""),
        "comparator": str(peco.get("comparator") or ""),
        "exposures": concepts("exposures"),
        "outcomes": concepts("outcomes"),
        "inclusion": [str(r) for r in protocol.get("inclusion") or []],
        "exclusion": [str(r) for r in protocol.get("exclusion") or []],
        "year_min": int(protocol.get("year_min") or 0),
        "sources": [str(s) for s in protocol.get("sources") or []],
        "search_strings": [str(s) for s in protocol.get("search_strings") or []],
        "lenses": [
            {key: str(x.get(key) or "") for key in ("string", "cell", "why")}
            for x in protocol.get("lenses") or []
            if isinstance(x, dict)
        ],
        "amendment_reason": str(protocol.get("amendment_reason") or ""),
    }
    if isinstance(rule := protocol.get("stop_rule"), dict):
        payload["stop_rule"] = {k: int(v) for k, v in rule.items() if isinstance(v, int)}
    _emit(ctx, "search.protocol", payload)


def emit_search_plan(
    ctx: Any,
    protocol: dict[str, Any],
    asked: dict[str, list[str]],
    sources: list[str],
    round_number: int,
) -> dict[str, str]:
    """Emit search strategies, sources, queries, and outbound requests. Returns ``query -> qid``."""
    queries = list(asked.keys())
    if not queries:
        return {}
    exposures = protocol.get("exposures") or []
    outcomes = protocol.get("outcomes") or []
    strategy_id = f"S{round_number}"
    angle_label = (
        f"Round {round_number}: {exposures[0].get('label', 'Search')}"
        if exposures and isinstance(exposures[0], dict)
        else f"Search round {round_number}"
    )
    why = _clip(
        str(protocol.get("question") or "")
        or ", ".join(
            f"{e.get('label', e.get('key', ''))} → {o.get('label', o.get('key', ''))}"
            for e in exposures[:2]
            for o in outcomes[:2]
            if isinstance(e, dict) and isinstance(o, dict)
        ),
        180,
    )
    _emit(
        ctx,
        "search.strategy",
        {
            "key": f"strategy:{strategy_id}",
            "scope": "stage-03",
            "strategy": {
                "id": strategy_id,
                "title": angle_label,
                "why": why,
                "sub_question_ids": [],
            },
        },
    )
    _emit(
        ctx,
        "search.sources",
        {
            "key": "sources",
            "scope": "stage-03",
            "sources": [{"id": src, "name": _source_name(src)} for src in sources],
            "delay_ms": 0,
        },
    )
    qids: dict[str, str] = {}
    for index, query_text in enumerate(queries, start=1):
        qid = f"r{round_number}-q{index}"
        qids[query_text] = qid
        _emit(
            ctx,
            "search.query",
            {
                "key": f"query:{qid}",
                "scope": "stage-03",
                "query": {"id": qid, "strategy_id": strategy_id, "text": query_text},
            },
        )
    for query_text, src_list in asked.items():
        qid = qids[query_text]
        for src in src_list:
            _emit(
                ctx,
                "literature.request",
                {
                    "key": f"req:{qid}:{src}",
                    "scope": "stage-04",
                    "query_id": qid,
                    "source_id": src,
                },
            )
    return qids


def emit_search_results(
    ctx: Any,
    ws: Any,
    qids: dict[str, str],
    report: Any,
    entries: list[dict[str, Any]],
    added: list[Any],
    round_number: int,
) -> None:
    """Emit per-(query, source) hit counts and the deduplicated collection summary."""
    for entry in entries:
        query_text = str(entry.get("query") or "")
        src = str(entry.get("source") or "")
        qid = qids.get(query_text)
        if not qid or not src:
            continue
        _emit(
            ctx,
            "literature.batch",
            {
                "key": f"hits:{qid}:{src}",
                "scope": "stage-04",
                "query_id": qid,
                "source_id": src,
                "hits": int(entry.get("hits") or 0),
            },
        )
    all_entries = ws.get("search_log") or entries
    all_records = ws.get("records") or added
    raw = sum(int(e.get("hits") or 0) for e in all_entries)
    unique = len(all_records)
    duplicates = max(0, raw - unique)
    per_source: dict[str, dict[str, Any]] = {}
    for src, stats in (getattr(report, "per_source", None) or {}).items():
        per_source[src] = {
            "requests": int(getattr(stats, "requests", 0)),
            "papers": int(getattr(stats, "papers", 0)),
            "errors": list(getattr(stats, "errors", []) or []),
        }
    _emit(
        ctx,
        "literature.collected",
        {
            "key": "collected",
            "scope": "stage-04",
            "raw": raw,
            "unique": unique,
            "duplicates": duplicates,
            "files": [
                {
                    "name": "records.json",
                    "detail": f"{unique} unique papers (round {round_number})",
                },
            ],
            "collected_at": datetime.now(UTC).isoformat(),
            "per_source": per_source,
        },
    )


# -- Screen (stage 05) ---------------------------------------------------------------------------


def emit_screen_criteria(ctx: Any, protocol: Any, total: int) -> None:
    inclusion = [str(r) for r in (getattr(protocol, "inclusion", None) or [])]
    exclusion = [f"Exclude: {r}" for r in (getattr(protocol, "exclusion", None) or [])]
    rules = [*inclusion, *exclusion][:8]
    _emit(
        ctx,
        "screen.criteria",
        {
            "key": "criteria",
            "scope": "stage-05",
            "rules": rules or ["Match protocol inclusion and exclusion rules"],
            "candidates": total,
        },
    )


def emit_screen_flow(ctx: Any, ws: Any) -> None:
    """The PRISMA counts and the agreement of the screeners, as stored in the workspace."""
    if ws is None:
        return
    prisma = dict(ws.get("prisma") or {})
    screening = list(ws.get("screening") or [])
    whom = [{d.get("screener") for d in s.get("decisions") or []} for s in screening]
    _emit(
        ctx,
        "screen.flow",
        {
            "key": "flow",
            "scope": "stage-05",
            **{
                k: int(prisma.get(k) or 0)
                for k in (
                    "identified",
                    "duplicates_removed",
                    "screened",
                    "not_screened",
                    "included",
                    "excluded",
                    "title_only",
                    "excluded_by_researcher",
                    "included_by_researcher",
                )
            },
            "excluded_by_reason": {
                str(k): int(v) for k, v in (prisma.get("excluded_by_reason") or {}).items()
            },
            "kappa": ws.get("kappa"),
            "kappa_target": ws.get("screening_kappa_target"),
            "screeners": int(ws.get("screening_screeners") or 1),
            "checked_by_researcher": sum(
                len(c.get("shown") or [])
                for c in (ws.get("researcher_checks") or {}).get("screening") or []
                if c.get("by") == "researcher"
            ),
            "dual_screened": sum(1 for w in whom if {"first", "second"} <= w),
            "disagreements": sum(1 for w in whom if "third" in w),
        },
    )


def emit_screen_batch(
    ctx: Any, batch: list[Any], decisions: dict[str, list[Any]], title_ids: set[str]
) -> None:
    for record in batch:
        ds = decisions.get(record.record_id) or []
        if not ds:
            continue
        last = ds[-1]
        unread = record.record_id in title_ids
        included = bool(last.include and not unread)
        raw_reason = (
            "no_abstract"
            if unread and last.include
            else (last.reason.value if getattr(last, "reason", None) is not None else "")
        )
        purpose = str(getattr(last, "purpose", "") or "")
        cells = list(getattr(last, "cells", None) or [])
        reason = (
            purpose
            or (f"Matches {', '.join(cells[:2])}" if cells else "Meets protocol inclusion criteria")
            if included
            else (raw_reason or "Excluded by protocol criteria")
        )
        score = round(float(getattr(last, "score", 0.0) or 0.0), 3)
        cite = _citation(record)
        year = getattr(record, "year", None) or None
        venue = str(getattr(record, "venue", "") or "")
        _emit(
            ctx,
            "screen.eligibility",
            {
                "key": f"elig:{record.record_id}",
                "scope": "stage-05",
                "id": record.record_id,
                "title": record.title,
                "citation": cite,
                "venue": venue,
                "year": year,
                "score": score,
                "included": included,
                "reason": reason,
                # the researcher's own decision at a screening check, else the screeners'
                **({"by": "researcher"} if getattr(last, "screener", "") == "user" else {}),
            },
        )
        if included:
            _emit(
                ctx,
                "screen.kept",
                {
                    "key": f"kept:{record.record_id}",
                    "scope": "stage-05",
                    "paper": {
                        "id": record.record_id,
                        "citation": cite,
                        "title": record.title,
                        "venue": venue,
                        "year": year,
                        "relevance": score,
                        "quality": score,
                        "reason": reason,
                        "source": "",
                        "citations": 0,
                        **({"doi": record.doi} if getattr(record, "doi", "") else {}),
                    },
                },
            )
        else:
            _emit(
                ctx,
                "screen.rejected",
                {
                    "key": f"rejected:{record.record_id}",
                    "scope": "stage-05",
                    "paper": {
                        "id": record.record_id,
                        "title": record.title,
                        "venue": venue,
                        "false_friend": "",
                        "reason": raw_reason.replace("_", " ")
                        if raw_reason
                        else "Excluded by screening protocol",
                        "decision": "rejected",
                    },
                },
            )


# -- Read / Extract (stage 06) -------------------------------------------------------------------


#: What a reading may be for (``DeepRead.kind``).
_READ_FOR = ("cell", "mechanism", "rival", "method", "hypothesis")


def emit_card_extracted(
    ctx: Any, card: Any, record: Any, check: str = "", check_note: str = ""
) -> None:
    def _val(field: Any) -> str:
        return str(getattr(field, "value", None) or "").strip()

    def _quote(field: Any) -> str:
        return str(getattr(field, "quote", None) or "").strip()

    data_parts = [
        p for p in [_val(card.population), _val(card.setting), _val(card.sample_size)] if p
    ]
    effects = list(getattr(card, "effects", None) or [])
    metrics = list(
        dict.fromkeys(str(e.measure).strip() for e in effects if getattr(e, "measure", None))
    )
    findings_parts: list[str] = []
    finding_quotes: list[str] = []
    for e in effects[:4]:
        exp_t = str(getattr(e, "exposure_text", "") or getattr(e, "exposure", "")).replace("_", " ")
        out_t = str(getattr(e, "outcome_text", "") or getattr(e, "outcome", "")).replace("_", " ")
        val_t = (
            f" ({e.measure}: {e.value}{f' {e.unit}' if e.unit else ''})"
            if e.value is not None
            else ""
        )
        said = (
            "a level reported, no relation"
            if getattr(e, "kind", "") == "descriptive"
            else e.direction
        )
        findings_parts.append(f"{exp_t} → {out_t}: {said}{val_t}")
        if getattr(e, "quote", None):
            finding_quotes.append(str(e.quote).strip())

    quotes: dict[str, list[str]] = {}
    if q := _quote(card.theory):
        quotes["problem"] = [q]
    if q := _quote(card.design):
        quotes["method"] = [q]
    data_quotes = [
        q for q in [_quote(card.population), _quote(card.setting), _quote(card.sample_size)] if q
    ]
    if data_quotes:
        quotes["data"] = data_quotes
    if finding_quotes:
        quotes["findings"] = finding_quotes[:3]

    # The agent's purpose is stored as "<kind>: <reason>"; it says why the card was read, not what
    # the paper studies, so it is sent apart from the paper's problem.
    purpose = str(getattr(card, "extraction_reason", "") or "").strip()
    kind, _, why = purpose.partition(": ")
    if kind not in _READ_FOR:
        kind, why = "", purpose
    limitations = (
        "Read from abstract only (full text not inspected)."
        if getattr(card, "scope", "abstract") == "abstract"
        else ""
    )
    payload_card = {
        "id": card.card_id,
        "paper_id": card.record_id,
        "citation": _citation(record),
        "title": getattr(record, "title", None)
        or (record.get("title") if isinstance(record, dict) else ""),
        "evidence_scope": card.scope,
        "problem": _val(card.theory),
        "method": _val(card.design),
        "data": "; ".join(data_parts),
        "metrics": ", ".join(metrics),
        # two effects read the same way from the same words are one finding
        "findings": "; ".join(dict.fromkeys(findings_parts)),
        "limitations": limitations,
        "quotes": quotes,
        "read_for_kind": kind,
        "read_for": why.strip(),
        "check": check,
        "check_note": check_note,
    }
    _emit(
        ctx,
        "card.extracted",
        {
            "key": f"card:{card.card_id}",
            "scope": "stage-06",
            "card": payload_card,
        },
    )


# -- Synthesize (stage 07) -----------------------------------------------------------------------


def _concept_label(protocol: dict[str, Any] | None, side: str, key: str) -> str:
    for item in (protocol or {}).get(side) or []:
        if isinstance(item, dict) and item.get("key") == key:
            return str(item.get("label") or key)
    return key.replace("_", " ")


def concept_label(protocol: dict[str, Any] | None, side: str, key: str) -> str:
    """The label of a concept of the protocol (``side`` is exposures or outcomes), else its key."""
    return _concept_label(protocol, side, key)


def _directions_in_words(
    dirs: dict[str, int], exposure: str, outcome: str, *, falling_is_good: bool, unclear: bool
) -> str:
    """The direction counts of a cell (cards read on the good side of the outcome) in the words of
    the pair, so a reader sees which way the outcome moves and not a sign: "2 find lower dropout
    with higher grades". Where the good side of the outcome is unclear, the counts say good or bad
    side."""
    if unclear:
        words = {
            "positive": "the outcome on its good side",
            "negative": "the outcome on its bad side",
        }
    else:
        good, bad = ("lower", "higher") if falling_is_good else ("higher", "lower")
        words = {
            "positive": f"{good} {outcome} with higher {exposure}",
            "negative": f"{bad} {outcome} with higher {exposure}",
        }
    words |= {"null": "no change", "mixed": "results that disagree"}
    return ", ".join(
        f"{count} {'finds' if count == 1 else 'find'} {words.get(direction, direction)}"
        for direction, count in dirs.items()
        if count
    )


def emit_evidence_map(ctx: Any, ws: Any, evidence_map: Any) -> None:
    protocol = ws.get("protocol") if ws is not None else None
    cells = list(getattr(evidence_map, "cells", None) or [])
    cluster_idx = 0
    tension_idx = 0
    summary_parts: list[str] = []
    for cell in cells:
        card_ids = list(getattr(cell, "card_ids", None) or [])
        exp_label = _concept_label(protocol, "exposures", cell.exposure)
        out_label = _concept_label(protocol, "outcomes", cell.outcome)
        dirs = dict(getattr(cell, "directions", None) or {})
        certainty = getattr(cell, "certainty", None)
        if card_ids:
            cluster_idx += 1
            cid = f"C{cluster_idx}"
            dir_summary = _directions_in_words(
                dirs,
                exp_label,
                out_label,
                falling_is_good=bool(getattr(cell, "falling_is_good", False)),
                unclear=bool(getattr(cell, "direction_unclear", False)),
            )
            studies = "study" if len(card_ids) == 1 else "studies"
            claim = (
                f"{len(card_ids)} {studies}: {dir_summary}"
                f"{f' (certainty: {certainty})' if certainty else ''}."
                if dir_summary
                else f"{len(card_ids)} {studies} mapped to this pair."
            )
            summary_parts.append(f"{exp_label} → {out_label}: {claim}")
            _emit(
                ctx,
                "synthesis.cluster",
                {
                    "key": f"cluster:{cid}",
                    "scope": "stage-07",
                    "cluster": {
                        "id": cid,
                        "title": f"{exp_label} → {out_label}",
                        "claim": claim,
                        "card_ids": card_ids,
                        "cell": f"{cell.exposure} x {cell.outcome}",
                        "certainty": certainty,
                        "certainty_reasons": list(getattr(cell, "certainty_reasons", None) or []),
                        "lifted": list(getattr(cell, "certainty_lifted", None) or []),
                    },
                },
            )
            if dirs.get("positive", 0) > 0 and dirs.get("negative", 0) > 0:
                tension_idx += 1
                tid = f"X{tension_idx}"
                _emit(
                    ctx,
                    "synthesis.tension",
                    {
                        "key": f"tension:{tid}",
                        "scope": "stage-07",
                        "tension": {
                            "id": tid,
                            "between": [cid, cid],
                            "text": (
                                f"Studies on {exp_label} → {out_label} report opposite directions."
                            ),
                            "sides": [
                                {
                                    "claim": f"Positive direction ({dirs['positive']} studies)",
                                    "card_ids": card_ids,
                                },
                                {
                                    "claim": f"Negative direction ({dirs['negative']} studies)",
                                    "card_ids": card_ids,
                                },
                            ],
                        },
                    },
                )
    if summary_parts:
        _emit(
            ctx,
            "synthesis.overview",
            {
                "key": "overview",
                "scope": "stage-07",
                "text": " ".join(summary_parts[:4]),
            },
        )


def emit_gaps(ctx: Any, ws: Any, found: dict[str, Any]) -> None:
    protocol = ws.get("protocol") if ws is not None else None
    ranked = list(found.get("ranked") or [])
    if not ranked:
        return
    ranking_payload: list[dict[str, Any]] = []
    for priority, gap in enumerate(ranked, start=1):
        gid = str(gap.get("id") or f"G{priority}")
        exp_label = _concept_label(protocol, "exposures", str(gap.get("exposure") or ""))
        out_label = _concept_label(protocol, "outcomes", str(gap.get("outcome") or ""))
        reasons = [str(r).replace("_", " ") for r in (gap.get("reasons") or [])]
        text = (
            f"{exp_label} → {out_label}: {', '.join(reasons)}"
            if reasons
            else f"{exp_label} → {out_label}"
        )
        from_cards = list(gap.get("card_ids") or [])
        _emit(
            ctx,
            "synthesis.gap",
            {
                "key": f"gap:{gid}",
                "scope": "stage-07",
                "gap": {
                    "id": gid,
                    "text": text,
                    "from": from_cards,
                    "sub_question_ids": [],
                    "cell": f"{gap.get('exposure') or ''} x {gap.get('outcome') or ''}",
                },
            },
        )
        ranking_payload.append({"gap_id": gid, "priority": priority, "text": text})
    _emit(
        ctx,
        "synthesis.ranked",
        {
            "key": "ranking",
            "scope": "stage-07",
            "ranking": ranking_payload,
        },
    )


# -- Hypothesize (stage 08) ----------------------------------------------------------------------


def emit_hypothesis_drafted(ctx: Any, ws: Any, stored: dict[str, Any]) -> None:
    protocol = ws.get("protocol") if ws is not None else None
    hid = str(stored.get("id") or "H1")
    statement = str(stored.get("statement") or "")
    exp_label = _concept_label(protocol, "exposures", str(stored.get("exposure") or ""))
    out_label = _concept_label(protocol, "outcomes", str(stored.get("outcome") or ""))
    falsify_raw = stored.get("falsify")
    if isinstance(falsify_raw, dict):
        falsify = {
            "text": str(falsify_raw.get("text") or ""),
            "zone": list(falsify_raw.get("zone") or [None, None]),
            "unit": str(falsify_raw.get("unit") or ""),
        }
    else:
        falsify = {"text": str(falsify_raw or ""), "zone": [None, None], "unit": ""}
    estimand = stored.get("draft_estimand")
    estimand_text = ""
    if isinstance(estimand, dict):
        estimand_text = " · ".join(
            str(v) for k in ("contrast", "measure", "population") if (v := estimand.get(k))
        )
    contribution = str(stored.get("contribution_type") or "").replace("_", " ")
    rationale = str(
        stored.get("mechanism") or stored.get("direction_reason") or stored.get("kind_reason") or ""
    ).strip()
    _emit(
        ctx,
        "hypothesis.drafted",
        {
            "key": f"hypothesis:{hid}",
            "scope": "stage-08",
            "hypothesis": {
                "id": hid,
                "statement": statement,
                "short": _clip(statement, 90),
                "prediction": str(stored.get("prediction") or ""),
                "outcome": out_label,
                "exposure": exp_label,
                "estimand": estimand_text,
                "method": str(stored.get("claim_type") or ""),
                "sub_question": "",
                "gap": f"{exp_label} → {out_label}"
                + (f" ({contribution})" if contribution else ""),
                "novelty": str(
                    stored.get("kind_reason") or contribution or "Grounded in the evidence map"
                ),
                "rationale": rationale,
                "falsify": falsify,
                "evidence_refs": list(stored.get("card_ids") or []),
                "cell": (
                    f"{stored['exposure']} x {stored['outcome']}"
                    if stored.get("exposure") and stored.get("outcome")
                    else ""
                ),
            },
        },
    )


def emit_hypothesis_selected(ctx: Any, ids: list[str]) -> None:
    for hid in ids:
        _emit(
            ctx,
            "hypothesis.selected",
            {
                "key": f"selected:{hid}",
                "scope": "stage-08",
                "hypothesis_id": str(hid),
            },
        )
