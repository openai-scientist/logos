"""The story of the stage: the PRISMA counts, the evidence map, the gaps the researcher chose with
their six-sentence anatomy, and the limits of a rapid review of abstracts. Code builds it from
stored records; no model is called and no count comes from model text."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

from logos_contract.artifacts import StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace

from logos_hypothesis import gaps
from logos_hypothesis.evidence.models import (
    GAP_WORDS,
    REVIEW_LIMIT,
    EvidenceMap,
    GapType,
    NotScreenedReason,
)
from logos_hypothesis.evidence.search import build_prisma, failed_sources, not_searched
from logos_hypothesis.names import ENGINE_KEY

PRISMA = "prisma"
MAP = "evidence_map"
#: The kind of validity each cell gap limits; ``GAP_WORDS`` says how.
_GAP_LIMITS = {
    GapType.only_cross_sectional: Validity.internal,
    GapType.high_risk_of_bias: Validity.internal,
    GapType.not_in_this_population: Validity.external,
}


#: Why the screening left a found record out, in the words of the limit.
_NOT_SCREENED = {
    NotScreenedReason.round_cap: "the round cap",
    NotScreenedReason.budget: "the token budget",
    NotScreenedReason.deferred: "the chosen screening scope",
}
#: Why a card was read from its abstract although reading full text was on, in the words of the
#: limit (the reasons of ``evidence.cards``).
_UNREAD_WORDS = {
    "no_deep_reading_stated": "were kept without a stated reason to read them deeply",
    "no_open_access_address": "had no open-access address in its source record",
    "host_not_allowed": "had an open-access copy on a host the settings do not allow",
    "not_readable_or_failed": (
        "had an open-access copy that could not be read (a PDF, an error, or no methods or "
        "results section)"
    ),
}


STEPS = (
    ("search", "Literature search"),
    ("screening", "Screening"),
    ("cards", "Literature cards and appraisal"),
    ("map", "Evidence map"),
    ("synthesis", "Synthesis"),
    ("gaps", "Research gaps"),
    ("hypotheses", "Hypotheses"),
    ("rivals", "Rival explanations"),
)
#: Where a line of the decision log stands, by a part of its action name.
_DECISION_STEPS = {
    "synthes": "synthesis",
    "search": "search",
    "protocol": "search",
    "screen": "screening",
    "card": "cards",
    "apprais": "cards",
    "map": "map",
    "gap": "gaps",
    "rival": "rivals",
}
_SENTENCES = (
    "what is known",
    "why the gap exists",
    "evidence needed",
    "what the table can give",
    "what each result would mean",
    "assumption",
)


def _words(value: object) -> str:
    return "" if value is None else str(value).replace("_", " ")


def _namer(ws: Workspace) -> Callable[[object], str]:
    """Text with each stored card or record id replaced by the author and year of its paper."""
    names: dict[str, str] = {}
    for record in ws.get("records") or []:
        authors = record.get("authors") or []
        first = str(authors[0]).split()[-1] if authors else ""
        label = " ".join(x for x in (first, str(record.get("year") or "")) if x)
        if not first:
            label = str(record.get("title") or "a found paper")[:60]
        names[str(record.get("record_id"))] = label
    for card in ws.get("cards") or []:
        names[str(card.get("card_id"))] = names.get(str(card.get("record_id")), "a stored card")
    ids = sorted((i for i in names if i), key=len, reverse=True)
    found = re.compile("|".join(map(re.escape, ids))) if ids else None

    def named(text: object) -> str:
        said = "" if text is None else str(text).replace("`", "")
        return found.sub(lambda m: names[m.group(0)], said) if found else said

    return named


def _search(b: StoryBuilder, ws: Workspace) -> None:
    by_source: dict[str, dict[str, int]] = {}
    for entry in ws.get("search_log") or []:
        row = by_source.setdefault(str(entry.get("source")), {"queries": 0, "failed": 0, "hits": 0})
        row["queries"] += 1
        row["failed"] += bool(entry.get("error"))
        row["hits"] += entry.get("hits") or 0
    b.table(
        "search_coverage",
        "What each source was asked and what it returned",
        ["source", "queries", "queries failed", "records returned"],
        [[s, r["queries"], r["failed"], r["hits"]] for s, r in sorted(by_source.items())],
        sources=["search_log"],
    )
    if by_source:
        b.figure(
            "search_coverage",
            {"sources": len(by_source)},
            "Records each source returned",
            id="search_plot",
            chart="bar",
            rows=[{"label": s, "value": r["hits"]} for s, r in sorted(by_source.items())],
            unit="records",
            sources=["search_log"],
        )


def _cards(b: StoryBuilder, ws: Workspace, named: Callable[[object], str]) -> None:
    records = {r.get("record_id"): r for r in ws.get("records") or []}
    appraisals = {a.get("card_id"): a for a in ws.get("appraisals") or []}
    rows = []
    for card in ws.get("cards") or []:
        record = records.get(card.get("record_id")) or {}
        appraisal = appraisals.get(card.get("card_id")) or {}
        asked = ("population", "design", "sample_size")
        said = {k: (card.get(k) or {}).get("value") for k in asked}
        rows.append(
            [
                named(card.get("record_id")),
                record.get("title"),
                said["population"],
                said["design"],
                said["sample_size"],
                _words(card.get("scope") or "abstract"),
                _words(appraisal.get("risk_of_bias") or "not appraised"),
                named(appraisal.get("reason")),
            ]
        )
    b.table(
        "literature_cards",
        "The papers read, who they studied, how, and the appraisal of each",
        [
            "paper",
            "title",
            "people studied",
            "design",
            "sample",
            "read from",
            "risk of bias",
            "why",
        ],
        rows,
        sources=["cards", "appraisals"],
    )


def _synthesis(b: StoryBuilder, ws: Workspace, named: Callable[[object], str]) -> None:
    entries = ws.get("syntheses") or []
    b.table(
        "syntheses",
        "Whether the studies of each cell were pooled, and why",
        ["exposure", "outcome", "decision", "why", "studies pooled", "estimate", "lower", "upper"],
        [
            [
                _words(e.get("exposure")),
                _words(e.get("outcome")),
                _words(e.get("decision")),
                named(e.get("not_pooled_because") or e.get("reason")),
                (e.get("pooled") or {}).get("k"),
                (e.get("pooled") or {}).get("estimate"),
                (e.get("pooled") or {}).get("ci_low"),
                (e.get("pooled") or {}).get("ci_high"),
            ]
            for e in entries
        ],
        sources=["syntheses"],
    )
    for e in entries:
        if not (pooled := e.get("pooled")):
            continue
        rows = [
            {
                "label": named(s.get("card_id")),
                "value": s.get("value"),
                "low": s.get("ci_low"),
                "high": s.get("ci_high"),
            }
            for s in e.get("studies") or []
            if not s.get("reverse")
        ]
        rows.append(
            {
                "label": "pooled",
                "value": pooled.get("estimate"),
                "low": pooled.get("ci_low"),
                "high": pooled.get("ci_high"),
                "planned": True,
            }
        )
        b.figure(
            "synthesis",
            {"exposure": e.get("exposure"), "outcome": e.get("outcome")},
            "The results of the studies and their pooled estimate for one cell",
            chart="interval",
            rows=rows,
            unit=_words(e.get("scale")),
            sources=[str(s.get("card_id")) for s in e.get("studies") or []],
        )


def _hypotheses(b: StoryBuilder, ws: Workspace, named: Callable[[object], str]) -> None:
    held = ws.get("hypotheses") or []
    selected = ws.get("selected_set") or {}
    b.at("hypotheses")
    rows = []
    for h in held:
        hid = h.get("id")
        place = "not chosen"
        if hid in (selected.get("ids") or []):
            place = "primary" if hid == selected.get("primary") else "chosen"
        rows.append(
            [
                hid,
                named(h.get("statement")),
                _words(h.get("claim_type")),
                _words(h.get("prediction")),
                _words(h.get("basis")),
                named(h.get("mechanism")),
                place if selected else "not chosen yet",
            ]
        )
        b.evidence(str(hid), h.get("card_ids") or [])
    b.table(
        "hypotheses",
        "The hypotheses side by side",
        ["name", "statement", "claim", "predicts", "rests on", "mechanism", "in the set"],
        rows,
        sources=["hypotheses"],
    )
    b.at("rivals")
    b.table(
        "rivals",
        "Other explanations that would give the same pattern, and whether the table can tell",
        ["against", "kind", "explanation", "columns", "table can tell them apart", "why"],
        [
            [
                hid,
                _words(r.get("kind")),
                named(r.get("statement")),
                r.get("columns") or [],
                "yes" if r.get("distinguishable") else "no",
                named(r.get("distinguishing_note")),
            ]
            for hid, record in sorted((ws.get("rivals") or {}).items())
            for r in record.get("rivals") or []
        ],
        sources=["rivals"],
    )


def build_story(ws: Workspace) -> StageStory:
    b = StoryBuilder(ENGINE_KEY, ws, STEPS, _DECISION_STEPS)
    named = _namer(ws)
    b.at("search")
    _search(b, ws)

    # -- PRISMA counts
    b.at("screening")
    prisma = build_prisma(
        ws.get("search_log") or [],
        ws.get("records") or [],
        ws.get("screening") or [],
        ws.get("not_screened") or [],
    )
    counts = {
        "identified": prisma.identified,
        "duplicates_removed": prisma.duplicates_removed,
        "screened": prisma.screened,
        "excluded": prisma.excluded,
        "included": prisma.included,
        "not_screened": prisma.not_screened,
    }
    marks = {k: b.fact(f"prisma.{k}", v, PRISMA, unit="records") for k, v in counts.items()}
    by_source = {}
    for source, n in sorted(prisma.identified_by_source.items()):
        b.fact(f"prisma.source.{source}", n, PRISMA, unit="records")
        by_source[source] = n
    b.figure(
        "prisma_flow",
        {
            **counts,
            "excluded_by_reason": {k.value: v for k, v in prisma.excluded_by_reason.items()},
            "identified_by_source": by_source,
            "not_screened_by_reason": {
                k.value: v for k, v in prisma.not_screened_by_reason.items()
            },
        },
        f"Records identified {marks['identified']}, duplicates removed "
        f"{marks['duplicates_removed']}, not screened {marks['not_screened']}, screened "
        f"{marks['screened']}, excluded {marks['excluded']}, included {marks['included']}",
        chart="flow",
        rows=[
            {
                "step": "identified",
                "rows": counts["identified"],
                "left_out": [
                    {"step": "duplicates removed", "rows": counts["duplicates_removed"]},
                    {"step": "not screened", "rows": counts["not_screened"]},
                ],
            },
            {
                "step": "screened",
                "rows": counts["screened"],
                "left_out": [{"step": "excluded", "rows": counts["excluded"]}],
            },
            {"step": "included", "rows": counts["included"]},
        ],
        unit="records",
        sources=[PRISMA],
    )
    reasons = sorted(prisma.excluded_by_reason.items(), key=lambda x: -x[1])
    if reasons:
        b.figure(
            "exclusions",
            {"reasons": len(reasons)},
            "Why screened records were left out",
            chart="bar",
            rows=[{"label": _words(k.value), "value": v} for k, v in reasons],
            unit="records",
            sources=[PRISMA],
        )

    b.at("cards")
    _cards(b, ws, named)

    # -- evidence map
    b.at("map")
    stored_map = ws.get("evidence_map")
    evidence = EvidenceMap.model_validate(stored_map or {"cells": []})
    cells = []
    gap_cells: dict[GapType, int] = {}
    for i, cell in enumerate(evidence.cells):
        source = f"cell:{cell.exposure}/{cell.outcome}"
        b.fact(f"cell.c{i}.studies", cell.study_count, source, unit="studies")
        b.fact(f"cell.c{i}.exposure", cell.exposure, source)
        b.fact(f"cell.c{i}.outcome", cell.outcome, source)
        if cell.certainty is not None:
            b.fact(f"cell.c{i}.certainty", cell.certainty, source)
        for gap in cell.gaps:
            gap_cells[gap] = gap_cells.get(gap, 0) + 1
        cells.append(cell.model_dump(mode="json"))
    if stored_map is not None:
        b.figure(
            "evidence_map",
            {"cells": cells, "unplaced_card_ids": evidence.unplaced_card_ids},
            "Studies in each exposure and outcome cell of the evidence map",
            chart="heatmap",
            rows=[
                {"row": _words(c.exposure), "column": _words(c.outcome), "value": c.study_count}
                for c in evidence.cells
            ],
            unit="studies",
            sources=[MAP],
        )
        b.table(
            "map_cells",
            "How strong the literature of each cell is and what it lacks",
            ["exposure", "outcome", "studies", "certainty", "why", "gaps"],
            [
                [
                    _words(c.exposure),
                    _words(c.outcome),
                    c.study_count,
                    _words(c.certainty or "not rated"),
                    [named(r) for r in c.certainty_reasons],
                    [_words(g.value) for g in c.gaps],
                ]
                for c in evidence.cells
            ],
            sources=[MAP],
        )
    else:
        # no map figure without its reason: an empty map would read as a map with no studies
        limit = ws.get(REVIEW_LIMIT) or {}
        why = limit.get("reason") or "the review ended before the cards and appraisals it needs"
        b.limitation(
            Validity.external,
            f"The evidence map was not built: {why}.",
            MAP,
        )
    for gap, kind in _GAP_LIMITS.items():
        if n := gap_cells.get(gap):
            count = b.fact(f"gaps.{gap.value}", n, MAP, unit="cells")
            b.limitation(kind, f"{count} {GAP_WORDS[gap]}.", MAP)

    b.at("synthesis")
    _synthesis(b, ws, named)

    # -- search limits
    b.at("search")
    log = ws.get("search_log") or []
    for source, why in sorted(not_searched(log).items()):
        name = b.fact(f"search.not_searched.{source}.name", source, "search_log")
        b.limitation(
            Validity.external,
            f"The source {name} was not searched ({why}), so what it holds is missing from the "
            "review.",
            "search_log",
        )
    for source, queries in sorted(failed_sources(log).items()):
        name = b.fact(f"search.failed.{source}.name", source, "search_log")
        count = b.fact(
            f"search.failed.{source}.queries", len(queries), "search_log", unit="queries"
        )
        b.limitation(
            Validity.external,
            f"The source {name} failed for {count} queries, so the search saw less of the "
            "literature than it asked for.",
            "search_log",
        )
    # records the search found and the screening never reached: the literature is read in part
    b.at("screening")
    for reason, left in sorted(prisma.not_screened_by_reason.items()):
        count = b.fact(f"prisma.not_screened.{reason.value}", left, PRISMA, unit="records")
        b.limitation(
            Validity.external,
            f"{count} records the search found were never screened ({_NOT_SCREENED[reason]}), "
            "so the literature was read in part.",
            PRISMA,
        )
    b.at("cards")
    cut = ws.get(REVIEW_LIMIT) or {}
    if cut.get("reason") and (cut.get("cards_pending") or cut.get("appraisals_pending")):
        left_cards = b.fact(
            "review.cards_pending", cut["cards_pending"], REVIEW_LIMIT, unit="records"
        )
        left_appraisals = b.fact(
            "review.appraisals_pending", cut["appraisals_pending"], REVIEW_LIMIT, unit="cards"
        )
        chosen = cut.get("priority") or {}
        order = ""
        if cut.get("order") == "agent":
            read = b.fact(
                "review.priority_read", chosen.get("read", 0), REVIEW_LIMIT, unit="records"
            )
            listed = b.fact(
                "review.priority_listed", chosen.get("listed", 0), REVIEW_LIMIT, unit="records"
            )
            order = (
                f" {read} of the {listed} records the agent put first were read ahead of the "
                "screening order."
            )
        b.limitation(
            Validity.external,
            f"The reading of the literature stopped early ({cut['reason']}): {left_cards} "
            f"included records have no card and {left_appraisals} cards have no appraisal."
            f"{order}",
            REVIEW_LIMIT,
        )
    scopes = [c.get("scope", "abstract") for c in ws.get("cards") or []]
    if scopes:
        read = b.fact("cards.abstract_only", scopes.count("abstract"), "cards", unit="cards")
        total = b.fact("cards.total", len(scopes), "cards", unit="cards")
        if "full_text" in scopes:
            full = b.fact("cards.full_text", scopes.count("full_text"), "cards", unit="cards")
            tail = f"{full} also from the methods and results of an open-access full text."
        else:
            tail = "no full text was read."
        unread = Counter((ws.get("fulltext_unread") or {}).values())
        why = [
            f"{b.fact(f'cards.unread.{reason}', n, 'cards', unit='cards')} {words}"
            for reason, words in _UNREAD_WORDS.items()
            if (n := unread.get(reason))
        ]
        reasons = f" Why: {'; '.join(why)}." if why else ""
        b.limitation(
            Validity.internal,
            f"{read} of {total} evidence cards were read from the title and abstract; "
            f"{tail}{reasons}",
            "cards",
        )

    # -- the gaps the researcher chose, with their anatomy
    b.at("gaps")
    chosen = ws.get(gaps.SELECTED)
    if chosen is not None:
        if chosen.get("by") == "code":
            b.code_decided(
                f"{ENGINE_KEY}.select_gaps",
                "The gaps the agent proposed were kept because no researcher chose."
                if chosen.get("proposed")
                else "The top-ranked gaps were taken because no researcher chose.",
                chosen=",".join(chosen["ids"]),
                affected=[gaps.SELECTED],
            )
        for gap_id in chosen["ids"]:
            anatomy = next((a for a in ws.get(gaps.ANATOMY) or [] if a["gap_id"] == gap_id), None)
            if anatomy is None:
                continue
            b.figure(
                "gap_anatomy",
                {
                    "gap_id": gap_id,
                    "exposure": anatomy["exposure"],
                    "outcome": anatomy["outcome"],
                    "sentences": anatomy["sentences"],
                    "findings": anatomy["findings"],
                    "tags": anatomy.get("tags", []),
                    "confirmed": bool(chosen["confirmed"]),
                },
                "The six sentences that explain a gap the review chose",
                chart="table",
                rows=[
                    {"part": part, "what it says": named(sentence)}
                    for part, sentence in zip(_SENTENCES, anatomy["sentences"], strict=False)
                ],
                sources=[gap_id],
            )
    _hypotheses(b, ws, named)
    return b.build()
