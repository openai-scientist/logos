"""The artifacts the stage publishes, built from the workspace.

The builders read the workspace loosely: the hand-off is built even when contract items are still
open, and the run's gaps say what is missing."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from logos_contract.artifacts.hypothesis import (
    Construct,
    EvidenceArtifact,
    EvidenceCard,
    EvidenceGap,
    ExplorationScan,
    Falsify,
    HypothesesArtifact,
    Hypothesis,
    HypothesisVariables,
    Quantity,
)
from logos_contract.erp import DATA_INTELLIGENCE, SCIENTIFIC_FOUNDATION, ErpSection, section_key
from logos_contract.handoff import (
    DatasetReviewStatus,
    DatasetSnapshot,
    ExplorationTrace,
    HypothesisEntry,
    HypothesisSet,
    LiteratureBase,
    Origin,
    PopulationScope,
    ResearchIdea,
    ResearchQuestion,
    content_hash,
)
from logos_contract.handoff_decisions import DIRECTION, GAP, MECHANISM, Decision
from logos_engine import research_ledger
from logos_engine.erp import ledger_of, scientific_foundation_whole
from logos_engine.harness import Workspace

from logos_hypothesis import (
    candidates,
    exposure_listing,
    gaps,
    ideas,
    ledger,
    question_pin,
    study_intent,
)
from logos_hypothesis.evidence import brief, findings, synthesis
from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.evidence_map import (
    literature_summary,
    placed_effects,
    set_aside_cards,
    thin_cells,
)
from logos_hypothesis.evidence.models import (
    Card,
    EvidenceMap,
    NotScreenedReason,
    Prisma,
    Protocol,
    Record,
    ReviewMethod,
)
from logos_hypothesis.evidence.review_round import unextracted_gaps
from logos_hypothesis.evidence.screening import (
    agreement_restrictions,
    limit_line,
    unscreened_lines,
)
from logos_hypothesis.evidence.search import (
    RATE_LIMIT,
    build_prisma,
    failed_sources,
    not_searched,
    not_searched_line,
    source_cost,
    unsent_sources,
)
from logos_hypothesis.hypotheses import (
    EXPLORATION_SCANS,
    EXPOSURE_LISTING,
    direction_unclear,
    falling_is_good,
    handed_over,
    map_label,
    prior_support,
)
from logos_hypothesis.inquiry import inquiry_of

LITERATURE_BASE_ID = "literature-base"
HYPOTHESIS_SET_ID = "hypothesis-set"
RESEARCHER_REASON = "proposed by the researcher"
_QUOTED = ("population", "setting", "design", "sample_size", "theory")
#: The quoted fields that say what data a study used.
_DATA_FIELDS = ("population", "setting", "sample_size")


def _selected(ws: Workspace) -> list[dict[str, Any]]:
    """The hypotheses of the hand-off in the order of its selection."""
    selection = handed_over(ws)
    if selection is None:
        return []
    by_id = {h["id"]: h for h in ws.get("hypotheses") or []}
    return [by_id[i] for i in selection["ids"] if i in by_id]


def cards_with_support(ws: Workspace) -> list[dict[str, Any]]:
    """The stored cards; a card whose quotes were checked carries each result as data:
    ``quote_support`` (a known risk for the researcher and the reviewer) and ``concept_match``.
    The two verdicts decide which effects the evidence map places (``placed_effects``), so a
    reader can see why a card left a cell."""
    checks = {
        "quote_support": {s["card_id"]: s for s in ws.get("quote_support") or []},
        "concept_match": {s["card_id"]: s for s in ws.get(CONCEPT_MATCH) or []},
    }
    return [
        {
            **c,
            **{
                name: {k: v for k, v in found[c["card_id"]].items() if k != "card_id"}
                for name, found in checks.items()
                if c["card_id"] in found
            },
        }
        for c in ws.get("cards") or []
    ]


def _protocol(ws: Workspace) -> Protocol | None:
    raw = ws.get("protocol")
    return Protocol.model_validate(raw) if raw else None


def _label(protocol: Protocol | None, key: str) -> str:
    if protocol is not None:
        for concept in [*protocol.exposures, *protocol.outcomes]:
            if concept.key == key:
                return concept.label
    return key


def _estimand_text(estimand: dict[str, str]) -> str:
    # the agent often ends a part with its own period; one sentence end each, not two
    part = {k: str(v).strip().rstrip(".").rstrip() for k, v in estimand.items()}
    return (
        f"Population: {part['population']}. Contrast: {part['exposure_contrast']}. "
        f"Outcome: {part['outcome']}. Summary measure: {part['summary_measure']}."
    )


def _pinned(ws: Workspace) -> dict[str, str]:
    snapshot = ws.get("snapshot")
    if snapshot is None:
        return {}
    return {snapshot["id"]: content_hash(DatasetSnapshot.model_validate(snapshot))}


def population_of(ws: Workspace) -> list[PopulationScope] | None:
    """Who the hypotheses are about: the population rows of the question map, as code read them.
    None when the question names no population."""
    rows = [
        PopulationScope(
            column=row["column"],
            requirement=str(row.get("requirement") or ""),
            levels=[str(level) for level in row.get("levels") or []],
            confirmed=row.get("coverage_by") == "researcher",
        )
        for row in (ws.get("snapshot") or {}).get("question_map") or []
        if row.get("kind") == "population" and row.get("column")
    ]
    return rows or None


# -- hypotheses.json --------------------------------------------------------------------------


def _margin(h: dict[str, Any]) -> list[Quantity]:
    """The margin the cited cards suggest, with the card it comes from and the rule that sized it.
    Nothing when the cards give no size: a margin is never made up."""
    margin = h.get("sesoi_suggestion") or {}
    if margin.get("value") is None:
        return []
    cards = margin.get("card_ids") or []
    rule = str(margin.get("source") or "the size the cited studies report")
    return [
        Quantity(
            name="margin the cited studies suggest",
            value=f"{margin['value']:g}",
            unit=margin.get("metric"),
            provenance="source" if cards else "chosen",
            ref=cards[0] if cards else None,
            why=(
                f"{rule}; it was suggested before the design, and the margin the study locked "
                "is in the decision rule of the result package"
            ),
        )
    ]


def _gap_of(ws: Workspace, h: dict[str, Any]) -> str | None:
    """The chosen gap that ``h`` sits on: the first whose concept keys equal the hypothesis's, or
    whose exposure and outcome columns the hypothesis reads (a claim on raw columns has no key)."""
    variables = h["variables"]
    ranked = {g["id"]: g for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []}

    def on(g: dict[str, Any]) -> bool:
        if (g.get("exposure"), g.get("outcome")) == (h["exposure"], h["outcome"]):
            return True
        columns = ranked.get(g["id"], {})
        return bool(
            columns.get("exposure_column") in variables["exposure"]
            and columns.get("outcome_column") in variables["outcome"]
        )

    return next((g["id"] for g in chosen_gaps_of(ws) if on(g)), None)


def theory_refs(ws: Workspace, card_ids: list[str]) -> list[str]:
    """The cards the hypothesis rests on that state a theory or mechanism: the theory it was
    drawn from before any result, which the paper tells apart from a reading after the results."""
    stated = {
        raw["card_id"]
        for raw in ws.get("cards") or []
        if ((raw.get("theory") or {}).get("quote") or "").strip()
    }
    return [c for c in card_ids if c in stated]


def _hypothesis(ws: Workspace, h: dict[str, Any], protocol: Protocol | None) -> Hypothesis:
    variables = h["variables"]
    by_researcher = h["origin"] == "user"
    return Hypothesis(
        id=h["id"],
        statement=h["statement"],
        prediction=h["prediction"],
        exposure=_label(protocol, h["exposure"]),
        outcome=_label(protocol, h["outcome"]),
        estimand=_estimand_text(h["draft_estimand"]),
        variables=(
            HypothesisVariables(**variables)
            if variables["exposure"] or variables["outcome"]
            else None
        ),
        falsify=Falsify(**h["falsify"]),
        evidence_refs=list(h["card_ids"]),
        theory_refs=theory_refs(ws, h["card_ids"]),
        quantities=_margin(h),
        gap_id=_gap_of(ws, h),
        claim_type=h["claim_type"],
        confounders=[c["name"] for c in h["confounders"]],
        constructs=[Construct(**c) for c in h["constructs"]],
        origin=h["origin"],
        approved_by=h.get("approved_by"),
        new_reason=RESEARCHER_REASON if by_researcher else None,
        basis=h.get("basis"),
        map_label=map_label(ws, h),
        prior_support=prior_support(ws, h),
        difference=h.get("difference"),
        mechanism=ledger.value_of(ledger.held(ws), MECHANISM, h["id"]),
        population=population_of(ws),
    )


def build_hypotheses(ws: Workspace) -> HypothesesArtifact:
    """The primary artifact. A review that ends without a hypothesis still publishes it, empty,
    so the review it did (literature base, evidence) is kept; the open contract items are the
    run's gaps."""
    protocol = _protocol(ws)
    return HypothesesArtifact(
        hypotheses=[_hypothesis(ws, h, protocol) for h in _selected(ws)],
        exploration_scans=_scans_read(ws),
    )


def _scans_read(ws: Workspace) -> list[ExplorationScan]:
    """Each scan of the exploration rows that was answered: what it read and how many pairs it
    tested, with no estimate. The Platform keeps them in the project record."""
    digest = ((ws.get("snapshot") or {}).get("split") or {}).get("mask_digest")
    return [
        ExplorationScan(
            scan_id=scan["scan_id"],
            op=scan["op"],
            args_digest=scan["args_digest"],
            rows_digest=digest,
            rows=scan["rows"],
            pairs_tested=scan["pairs_tested"],
        )
        for scan in ws.get(EXPLORATION_SCANS) or []
        if scan.get("status") == "answered"
    ]


# -- evidence.json ----------------------------------------------------------------------------


def _sentences(quotes: list[str]) -> str | None:
    """Quotes of the abstract as sentences, each as it stands with an end mark when it has none;
    None when there is no quote."""
    kept = [q.strip() for q in quotes if q.strip()]
    return " ".join(q if q[-1] in ".!?" else f"{q}." for q in kept) or None


#: An arXiv abstract address, new-style (2301.01234) or old-style (math/0601001), version optional.
_ARXIV_ABS = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/abs/"
    r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Za-z]{2})?/\d{7})(?:v\d+)?/?$",
    re.IGNORECASE,
)


def _card_doi(record: Record | None) -> str | None:
    """The record's DOI; for a preprint without one, the DOI arXiv registers for every paper,
    built only from an arXiv id the record's own address states."""
    if record is None:
        return None
    if record.doi:
        return record.doi
    found = _ARXIV_ABS.match(record.url or "")
    return f"10.48550/arXiv.{found.group(1)}" if found else None


def build_evidence(ws: Workspace) -> EvidenceArtifact:
    """One card per stored card, as the writing stage reads it: ``findings`` and ``data`` are the
    card's quotes from the abstract, so a sentence that rests on a card can be traced to a sentence
    of the paper's own abstract. A card names only the hypotheses of the published set."""
    records = {r["record_id"]: Record.model_validate(r) for r in ws.get("records") or []}
    citing: dict[str, list[str]] = {}
    for h in _selected(ws):
        for card_id in dict.fromkeys(
            i for step in h["evidence_trail"] for i in step.get("card_ids") or []
        ):
            citing.setdefault(card_id, []).append(h["id"])
    cards: list[EvidenceCard] = []
    for raw in ws.get("cards") or []:
        card = Card.model_validate(raw)
        record = records.get(card.record_id)
        quotes: dict[str, list[str]] = {}
        for name in _QUOTED:
            quote = getattr(card, name).quote
            if quote:
                quotes[name] = [quote]
        if card.effects:
            quotes["effects"] = [e.quote for e in card.effects]
        cards.append(
            EvidenceCard(
                card_id=card.card_id,
                title=record.title if record else "",
                paper_id=card.record_id,
                year=(record.year or None) if record else None,
                doi=_card_doi(record),
                url=(record.url or None) if record else None,
                # the contract's source every quote is checked against: for a card read from a
                # full text it also holds the methods and results the quotes came from
                abstract=findings.source_of(card, record, ws.get("fulltext")) if record else None,
                findings=_sentences(quotes.get("effects", [])),
                data=_sentences([q for name in _DATA_FIELDS for q in quotes.get(name, [])]),
                theory=_sentences(quotes.get("theory", [])),
                quotes=quotes,
                hypothesis_ids=citing.get(card.card_id, []),
            )
        )
    protocol = _protocol(ws)
    found, left_out = findings.of_cards(
        [Card.model_validate(raw) for raw in ws.get("cards") or []],
        records,
        [*protocol.exposures, *protocol.outcomes] if protocol else [],
        ws.get("fulltext"),
    )
    prisma = _prisma(ws)
    return EvidenceArtifact(
        cards=cards,
        gaps=_evidence_gaps(ws, {c.card_id for c in cards}),
        findings=found,
        summary=findings.summary_of(
            list(prisma.identified_by_source), prisma.identified, prisma.included, found, left_out
        ),
    )


def _prisma(ws: Workspace) -> Prisma:
    return build_prisma(
        ws.get("search_log") or [],
        ws.get("records") or [],
        ws.get("screening") or [],
        ws.get("not_screened") or [],
    )


def _evidence_gaps(ws: Workspace, known: set[str]) -> list[EvidenceGap]:
    """The chosen gaps as the writing stage reads them: the sentences that explain a gap as its
    text, the cards of the gap that the artifact holds, and the hypotheses on its cell."""
    selected = _selected(ws)
    out: list[EvidenceGap] = []
    for gap in chosen_gaps_of(ws):
        text = " ".join(gap.get("sentences") or [])
        if not text:
            continue
        out.append(
            EvidenceGap(
                gap_id=gap["id"],
                text=text,
                card_ids=[c for c in gap.get("card_ids") or [] if c in known],
                hypothesis_ids=[
                    h["id"]
                    for h in selected
                    if (h["exposure"], h["outcome"]) == (gap.get("exposure"), gap.get("outcome"))
                ],
            )
        )
    return out


# -- literature_base.json ---------------------------------------------------------------------


#: The BibTeX entry type of a source's own publication type; no type, or one not listed, is a
#: ``misc``: the type of a reference is never guessed.
_BIBTEX_TYPES = {
    "journal-article": "article",
    "article": "article",
    "journalarticle": "article",
    "review": "article",
    "proceedings-article": "inproceedings",
    "conference": "inproceedings",
    "book": "book",
    "book-chapter": "incollection",
    "booksection": "incollection",
}
#: The BibTeX field that holds the venue of each entry type.
_VENUE_FIELDS = {"article": "journal", "inproceedings": "booktitle", "incollection": "booktitle"}


def _clean(value: object) -> str:
    return re.sub(r"[{}]", "", str(value))


def _bibtex_author(name: str) -> str:
    """One author as BibTeX reads it: a name that holds ``and`` or a comma is one name, braced."""
    name = _clean(name).strip()
    return f"{{{name}}}" if re.search(r"\band\b|,", name) else name


def _bibtex(records: list[Record]) -> str:
    """One entry per record, with every field the source's record gave and none it did not."""
    entries = []
    for record in records:
        kind = _BIBTEX_TYPES.get(record.type.lower(), "misc")
        fields = [("title", record.title)]
        if record.authors:
            fields.append(("author", " and ".join(_bibtex_author(n) for n in record.authors)))
        if record.venue:
            fields.append((_VENUE_FIELDS.get(kind, "howpublished"), record.venue))
        if record.year:
            fields.append(("year", str(record.year)))
        if record.volume:
            fields.append(("volume", record.volume))
        if record.issue:
            fields.append(("number", record.issue))
        if record.pages:
            fields.append(("pages", re.sub(r"(?<!-)-(?!-)", "--", record.pages)))
        if record.doi:
            fields.append(("doi", record.doi))
        if record.url:
            fields.append(("url", record.url))
        body = ",\n".join(
            f"  {name} = {{{value if name == 'author' else _clean(value)}}}"
            for name, value in fields
        )
        entries.append(f"@{kind}{{{record.record_id},\n{body}\n}}")
    return "\n\n".join(entries)


def references_of(records: list[Record], cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The included studies as structured references. ``key`` is the BibTeX key and the
    ``reference_key`` of each card of the study, so a card id leads to its title, authors and
    source; a field the source did not give is absent."""
    card_of = {c["record_id"]: c["card_id"] for c in cards}
    out: list[dict[str, Any]] = []
    for record in records:
        reference: dict[str, Any] = {"key": record.record_id, "title": record.title}
        if record.record_id in card_of:
            reference["card_id"] = card_of[record.record_id]
        if record.authors:
            reference["authors"] = list(record.authors)
        for name, value in (
            ("year", record.year or None),
            ("venue", record.venue),
            ("volume", record.volume),
            ("issue", record.issue),
            ("pages", record.pages),
            ("type", record.type),
            ("doi", record.doi),
            ("url", record.url),
        ):
            if value:
                reference[name] = value
        out.append(reference)
    return out


def chosen_gaps_of(ws: Workspace) -> list[dict[str, Any]]:
    """The gaps the review chose, as code stored them: the cell, what a study on it would add
    (the gap kind), why it stays open, the cards it rests on and the sentences that explain it."""
    chosen = ws.get(gaps.SELECTED)
    if not chosen:
        return []
    ranked = {g["id"]: g for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []}
    explained = {a["gap_id"]: a for a in ws.get(gaps.ANATOMY) or []}
    out: list[dict[str, Any]] = []
    for gap_id in chosen["ids"]:
        gap, anatomy = ranked.get(gap_id), explained.get(gap_id)
        if gap is None and anatomy is None:
            continue
        entry: dict[str, Any] = {
            "id": gap_id,
            "chosen_by": chosen["by"],
            "confirmed": bool(chosen["confirmed"]),
        }
        if gap is not None:
            for name in ("exposure", "outcome", "label", "kind", "reasons", "studies", "card_ids"):
                entry[name] = gap[name]
            entry["certainty"] = gap.get("certainty")
        if anatomy is not None:
            entry["sentences"] = anatomy["sentences"]
            entry["tags"] = anatomy.get("tags", [])
        out.append(entry)
    return out


def _protocol_versions(ws: Workspace) -> list[dict[str, Any]]:
    """Each protocol version once, in its locked form when it was locked."""
    by_version: dict[int, dict[str, Any]] = {}
    for protocol in ws.versions("protocol"):
        by_version[protocol["version"]] = protocol
    return [by_version[v] for v in sorted(by_version)]


def review_restrictions(ws: Workspace) -> list[str]:
    """What restricts this review, in words written by code: it is a rapid review, it read
    abstracts only, and it searched the sources that the search log shows."""
    log = ws.get("search_log") or []
    hits: dict[str, int] = {}
    queries: dict[str, int] = {}
    for entry in log:
        hits[entry["source"]] = hits.get(entry["source"], 0) + entry["hits"]
        queries[entry["source"]] = queries.get(entry["source"], 0) + 1
    failed = failed_sources(log)
    external = failed_sources(log, rate_limited=True)
    unsent = unsent_sources(log)
    limited = {s: len(external.get(s, [])) - len(unsent.get(s, [])) for s in hits}
    never = not_searched(log)
    searched = [
        f"{not_searched_line(source, never[source])}: what it holds is missing from the review"
        if source in never
        else f"{source} returned {hits[source]} records for {queries[source]} queries"
        + (f", {len(failed[source])} of them failed" if source in failed else "")
        + (
            f" (the source answered HTTP {RATE_LIMIT}, a rate limit, for {limited[source]} "
            "of them: an external gap of the search, so fewer sources answered)"
            if limited[source]
            else ""
        )
        + (
            f" ({len(unsent[source])} of them were never sent, because the client had stopped "
            "asking this source after its rate limits)"
            if source in unsent
            else ""
        )
        for source in sorted(hits)
    ]
    protocol = _protocol(ws)
    unsearched = sorted(set(protocol.sources) - set(hits)) if protocol else []
    unnamed = sorted(set(hits) - set(protocol.sources)) if protocol else []
    scopes = [c.get("scope", "abstract") for c in ws.get("cards") or []]
    restrictions = [
        "Rapid review: the methods of a systematic review were restricted to fit the time and "
        "cost of one run (model screeners, a quick appraisal, no pooled estimate).",
        f"Abstracts only: {scopes.count('abstract')} of {len(scopes)} evidence cards were read "
        "from the title and abstract; "
        + (
            f"{scopes.count('full_text')} were read from the abstract and the methods and "
            "results of an open-access full text."
            if "full_text" in scopes
            else "no full text was read."
        ),
        "Sources searched: " + ("; ".join(searched) if searched else "none") + ".",
    ]
    if unsearched:
        restrictions.append(
            "Named in the protocol but not searched: " + ", ".join(unsearched) + "."
        )
    restrictions.extend(
        f"Search cost by cell: {line}." for line in source_cost(ws.get("protocol") or {}, log)
    )
    if unnamed:
        restrictions.append("Searched but not named in the protocol: " + ", ".join(unnamed) + ".")
    designs = Counter(str(a["design"]) for a in ws.get("appraisals") or [])
    if designs:
        restrictions.append(
            "Included studies by appraised design, to read against the protocol's inclusion "
            "criteria: "
            + ", ".join(f"{name} {count}" for name, count in sorted(designs.items()))
            + "."
        )
    restrictions.extend(agreement_restrictions(ws))
    return [*restrictions, *exposure_listing.record_lines(ws.get(EXPOSURE_LISTING) or [])]


def _published_map(ws: Workspace) -> EvidenceMap:
    stored = ws.get("evidence_map") or {"cells": []}
    return EvidenceMap.model_validate({**stored, "restrictions": review_restrictions(ws)})


def build_literature_base(ws: Workspace) -> LiteratureBase:
    search_log = ws.get("search_log") or []
    records = ws.get("records") or []
    screening = ws.get("screening") or []
    included = {s["record_id"] for s in screening if s["include"]}
    aside = set_aside_cards(ws)
    # a card whose findings the researcher set aside stays in the base, marked with their note
    cards = [
        {
            **c,
            "reference_key": c["record_id"],
            **({"set_aside_by_researcher": aside[c["card_id"]]} if c["card_id"] in aside else {}),
        }
        for c in cards_with_support(ws)
    ]
    cited = [Record.model_validate(r) for r in records if r["record_id"] in included]
    return LiteratureBase(
        id=LITERATURE_BASE_ID,
        version=1,
        pinned=_pinned(ws),
        protocol_versions=_protocol_versions(ws),
        search_log=search_log,
        prisma_flow=build_prisma(
            search_log,
            records,
            screening,
            ws.get("not_screened") or [],
        )
        .model_copy(update={"method": review_method(ws)})
        .model_dump(mode="json"),
        screening=screening,
        screening_agreement=ws.get("kappa"),
        evidence_cards=cards,
        appraisals=ws.get("appraisals") or [],
        evidence_map=_published_map(ws).model_dump(mode="json"),
        bibtex=_bibtex(cited),
        references=references_of(cited, cards),
        chosen_gaps=chosen_gaps_of(ws),
        decisions=[r for r in ledger.held(ws) if r.kind == GAP or r.id in brief.records_of(ws)],
        brief=ws.get(brief.OBJECT) or [],
        syntheses=ws.get(synthesis.OBJECT) or [],
    )


def review_method(ws: Workspace) -> ReviewMethod:
    """How the review was run and, in plain sentences, what it did not do."""
    depth = brief.depth(ws)
    log = ws.get("search_log") or []
    limits = ws.get("limits") or {}
    screeners = int(ws.get("screening_screeners") or (1 if depth == "brief" else 2))
    failed = {
        source: next(e["error"] for e in reversed(log) if e["source"] == source and e["error"])
        for source in failed_sources(log)
    }
    rounds = int(limits.get("max_search_rounds") or 1)
    not_done = [
        f"{source} did not answer every query ({error}), so what it holds is missing"
        for source, error in sorted(failed.items())
    ]
    not_done.extend(
        f"{not_searched_line(source, why)}, so what it holds is missing"
        for source, why in sorted(not_searched(log).items())
    )
    if screeners == 1:
        not_done.append(limit_line("one_screener"))
    rounds_run = max((e["round"] for e in log), default=0)
    not_done.append(
        f"The review ran {rounds_run} search rounds. Its planning reference was {rounds}. "
        "The relevance of additional evidence to the hypotheses determines whether to continue."
    )
    not_done.extend(unextracted_gaps(ws))
    not_done.extend(
        unscreened_lines([NotScreenedReason(n["reason"]) for n in ws.get("not_screened") or []])
    )
    return ReviewMethod(
        depth=depth,  # type: ignore[arg-type]
        screeners=screeners,
        rounds_allowed=max(rounds, rounds_run),
        rounds_run=rounds_run,
        sources_asked=sorted({e["source"] for e in log}),
        sources_failed=failed,
        coverage_gaps=thin_cells(ws),
        not_done=not_done,
    )


# -- hypothesis_set.json ----------------------------------------------------------------------


def _placed(ws: Workspace, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cards as the evidence map counts them: without the effects judged unsupported or about
    another construct."""
    found = placed_effects(
        [Card.model_validate(c) for c in cards], ws.get("quote_support"), ws.get(CONCEPT_MATCH)
    )
    return [c.model_dump(mode="json") for c in found]


def prior_art_summary(
    cards: list[dict[str, Any]], appraisals: list[dict[str, Any]], exposure: str, outcome: str
) -> dict[str, Any] | None:
    """What the studies of a claim's cell looked like, counted from their cards and appraisals;
    ``None`` when no card reports the pair."""
    found = {
        c["card_id"]: sorted(
            {
                e["measure"]
                for e in c.get("effects") or []
                if (e["exposure"], e["outcome"]) == (exposure, outcome)
            }
        )
        for c in cards
    }
    found = {card_id: measures for card_id, measures in found.items() if measures}
    if not found:
        return None
    appraised = [a for a in appraisals if a["card_id"] in found]
    return {
        "studies": len(found),
        "population_differs": sum(1 for a in appraised if not a["population_match"]),
        "measures": sorted({m for measures in found.values() for m in measures}),
        "designs": sorted({str(a["design"]) for a in appraised}),
    }


def _with_synthesis(
    ws: Workspace, h: dict[str, Any], summary: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The literature summary of a hypothesis with the agent's synthesis of its cell, when one
    was written."""
    found = synthesis.summary_of(ws, h["exposure"], h["outcome"])
    return summary if summary is None or found is None else {**summary, "synthesis": found}


def _entry(
    ws: Workspace,
    h: dict[str, Any],
    primary: str,
    cards: list[dict[str, Any]],
    appraisals: list[dict[str, Any]],
    records: list[Decision],
) -> HypothesisEntry:
    """One hypothesis of the set; its prediction, mechanism and confounders are the records in
    force."""
    variables = h["variables"]
    stratifiers = list(variables.get("stratifiers") or [])
    columns = [
        *variables["exposure"],
        *variables["outcome"],
        *variables["covariates"],
        *stratifiers,
    ]
    cited = [c for c in cards if c["card_id"] in h["card_ids"]]
    prediction = ledger.value_of(records, DIRECTION, h["id"], h["prediction"])
    return HypothesisEntry(
        id=h["id"],
        statement=h["statement"],
        claim_key=h["claim_key"],
        pair_key=h.get("pair_key"),
        claim_type=h["claim_type"],
        primary=h["id"] == primary,
        draft_estimand=h["draft_estimand"],
        variables=list(dict.fromkeys(columns)),
        exposure=list(variables["exposure"]),
        outcome=list(variables["outcome"]),
        covariates=list(variables["covariates"]),
        stratifiers=stratifiers,
        prediction=prediction,
        constructs=[c["concept"] for c in h["constructs"]],
        construct_fit=[dict(c) for c in h["constructs"]] or None,
        confounders=ledger.confounders(records, h),
        prior_effect_range=h["prior_effect_range"],
        sesoi_suggestion=h.get("sesoi_suggestion"),
        literature_summary=_with_synthesis(
            ws,
            h,
            literature_summary(
                cited,
                h["exposure"],
                h["outcome"],
                prediction,
                falling_is_good(ws, h),
                direction_unclear(ws, h),
            )
            if cited
            else None,
        ),
        falsification=h["falsify"]["text"],
        contribution_type=h["contribution_type"],
        origin=Origin(h["origin"]),
        approved_by=h.get("approved_by"),
        evidence_trail=h["evidence_trail"],
        prior_art_summary=prior_art_summary(
            _placed(ws, cards), appraisals, h["exposure"], h["outcome"]
        ),
        basis=h.get("basis"),
        map_label=map_label(ws, h),
        prior_support=prior_support(ws, h),
        difference=h.get("difference"),
        mechanism=ledger.value_of(records, MECHANISM, h["id"]),
        intent=(ws.get(study_intent.KEY) or {}).get("intent"),
        exploration=ExplorationTrace(**h["exploration"]) if h.get("exploration") else None,
        inquiry=inquiry_of(ws, h),
        population=population_of(ws),
    )


def _cited_cards(
    ws: Workspace, entries: list[HypothesisEntry], records: list[Decision]
) -> list[dict[str, Any]]:
    """The cards the set cites, as the literature base holds them, trimmed to what a design reads:
    the study (title, year), its design and population, and each effect with its quote."""
    ids: set[str] = set()
    for e in entries:
        ids.update(i for step in e.evidence_trail for i in step.get("card_ids") or [])
        ids.update((e.prior_effect_range or {}).get("card_ids") or [])
        ids.update((e.sesoi_suggestion or {}).get("card_ids") or [])
    refs = [ref for d in records for ref in d.evidence_refs]
    ids.update(ref.removeprefix("card:") for ref in refs if ref.startswith("card:"))
    studies = {r["record_id"]: r for r in ws.get("records") or []}
    kept = ("exposure", "outcome", "measure", "value", "ci_low", "ci_high", "direction", "quote")
    return [
        {
            "card_id": c["card_id"],
            "record_id": c["record_id"],
            "title": studies.get(c["record_id"], {}).get("title", ""),
            "year": studies.get(c["record_id"], {}).get("year", 0),
            "design": c.get("design") or {},
            "population": c.get("population") or {},
            "effects": [{k: e.get(k) for k in kept} for e in c.get("effects") or []],
            **({"reading_purpose": c["extraction_reason"]} if c.get("extraction_reason") else {}),
        }
        for c in ws.get("cards") or []
        if c["card_id"] in ids
    ]


def build_hypothesis_set(ws: Workspace) -> HypothesisSet | None:
    """The set of ``handed_over``, its failed checks recorded as gaps; ``None`` with no
    hypothesis."""
    selection = handed_over(ws)
    if selection is None:
        return None
    by_id = {h["id"]: h for h in ws.get("hypotheses") or []}
    base = build_literature_base(ws)
    appraisals = ws.get("appraisals") or []
    records = ledger.held(ws)
    entries = [
        _entry(ws, by_id[i], selection["primary"], ws.get("cards") or [], appraisals, records)
        for i in selection["ids"]
    ]
    question = ws.get(question_pin.OBJECT)
    if question and question.get("refines") and selection.get("approved_by") == "researcher":
        question = {**question, "approval_gate_id": selection.get("gate_id")}
    audit = (ws.get("snapshot") or {}).get("dataset_review")
    built = HypothesisSet(
        id=HYPOTHESIS_SET_ID,
        version=1,
        pinned={**_pinned(ws), base.id: content_hash(base)},
        question=ResearchQuestion.model_validate(question) if question else None,
        dataset_review=DatasetReviewStatus.model_validate(audit) if audit else None,
        hypotheses=entries,
        evidence_cards=_cited_cards(ws, entries, records),
        not_studied=list(selection.get("not_studied") or []),
        research_ideas=[ResearchIdea.model_validate(i) for i in ws.get(ideas.OBJECT) or []],
        candidate_dispositions=candidates.dispositions(ws),
        origin_readiness=[
            *candidates.readiness(ws, selection["ids"]),
            *([row] if (row := candidates.question_row(ws)) else []),
        ],
        decisions=records,
        ledger=research_ledger.carry(
            ws,
            case=research_ledger.hypothesis_entries(
                [by_id[i] for i in selection["ids"]], "hypothesis"
            ),
        ),
    )
    return built.model_copy(update={"erp_sections": [_foundation(ws, built, base)]})


def _foundation(ws: Workspace, held: HypothesisSet, base: LiteratureBase) -> ErpSection:
    """The section of the result package this stage owns: the whole of what it knew of the field,
    built on the data intelligence it was given."""
    upstream = {
        section_key(s["key"]): s["sha256"]
        for s in (ws.get("snapshot") or {}).get("erp_sections") or []
        if s["key"] == DATA_INTELLIGENCE
    }
    return ErpSection.build(
        SCIENTIFIC_FOUNDATION,
        scientific_foundation_whole(
            held.model_dump(mode="json"),
            base.model_dump(mode="json"),
            getattr(ws.ctx, "language", "en"),
        ),
        {**upstream, **ledger_of(held.decisions)},
    )
