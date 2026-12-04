"""The story of the stage: the PRISMA counts, the evidence map, the gaps the researcher chose with
their six-sentence anatomy, and the limits of a rapid review of abstracts. Code builds it from
stored records; no model is called and no count comes from model text."""

from __future__ import annotations

from collections import Counter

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


def build_story(ws: Workspace) -> StageStory:
    b = StoryBuilder(ENGINE_KEY, ws)

    # -- PRISMA counts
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
    )

    # -- evidence map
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

    # -- search limits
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
    for reason, left in sorted(prisma.not_screened_by_reason.items()):
        count = b.fact(f"prisma.not_screened.{reason.value}", left, PRISMA, unit="records")
        b.limitation(
            Validity.external,
            f"{count} records the search found were never screened ({_NOT_SCREENED[reason]}), "
            "so the literature was read in part.",
            PRISMA,
        )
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
            )
    return b.build()
