"""How much of the literature the search reached, measured by code after each round.

For the whole search and for each exposure x outcome cell, code counts the hits of every source,
the eligible records each source returned, and the eligible records each pair of sources both
returned. Over the two sources with most eligible records it estimates the eligible records that
neither found, with Chapman's form of the Lincoln-Petersen capture-recapture estimate:
N = (n1 + 1)(n2 + 1) / (m + 1) - 1, where n1 and n2 are the eligible records of each source and m
the ones both returned; the records missed are N less the n1 + n2 - m records found.

Search-completeness studies use the method this way: Spoor et al. (BMJ 1996, 313:342) treat a
database search and a hand search as two captures of the relevant trials, and Kastner et al. (J
Clin Epidemiol 2009, 62:149) treat each of four databases as one capture; both count the papers
the captures share after deduplication. Sources that index the same journals depend on each
other, which makes the estimate of what is missed too low, so it is read as a floor.

Here a record counts as eligible only once it is screened in; a found record not screened is
counted apart, never as eligible. With no shared eligible record the two captures say nothing
about each other and the estimate is not defined (Chapman's formula still gives a number, but it
only grows with the two counts)."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from logos_hypothesis.evidence.models import (
    CaptureEstimate,
    CellCoverage,
    Coverage,
    RoundCoverage,
    SourceOverlap,
)
from logos_hypothesis.evidence.protocol import query_cells

#: Places the estimate is rounded to.
_PLACES = 2


def chapman(first: int, second: int, both: int) -> float | None:
    """Chapman's estimate of all eligible records from two sources that found ``first`` and
    ``second`` of them, ``both`` in common; None when they share none (not defined)."""
    if min(first, second, both) < 0 or both > min(first, second):
        raise ValueError(f"cannot share {both} of {first} and {second} records")
    if both == 0:
        return None
    return (first + 1) * (second + 1) / (both + 1) - 1


def estimate(eligible: dict[str, set[str]]) -> CaptureEstimate:
    """The capture-recapture estimate over the two sources with most eligible records (ties by
    name). It is not defined with fewer than two sources or when the two share no record."""
    ranked = sorted(eligible, key=lambda source: (-len(eligible[source]), source))
    if len(ranked) < 2:
        return CaptureEstimate(
            sources=ranked,
            first=len(eligible[ranked[0]]) if ranked else 0,
            found=len(eligible[ranked[0]]) if ranked else 0,
            undefined="fewer than two sources were searched, so no second capture exists",
        )
    a, b = ranked[:2]
    first, second = eligible[a], eligible[b]
    both = len(first & second)
    found = len(first | second)
    base = CaptureEstimate(
        sources=[a, b], first=len(first), second=len(second), both=both, found=found
    )
    total = chapman(len(first), len(second), both)
    if total is None:
        return base.model_copy(
            update={
                "undefined": "the two sources with most eligible records share none of them, so "
                "their overlap gives no estimate"
            }
        )
    return base.model_copy(
        update={"total": round(total, _PLACES), "missed": round(total - found, _PLACES)}
    )


def _coverage(entries: list[dict[str, Any]], eligible: set[str], screened: set[str]) -> Coverage:
    hits: dict[str, int] = {}
    found: dict[str, set[str]] = {}
    for entry in entries:
        source = entry["source"]
        hits[source] = hits.get(source, 0) + entry["hits"]
        found.setdefault(source, set()).update(entry.get("record_ids") or [])
    kept = {source: ids & eligible for source, ids in found.items()}
    every = set().union(*found.values()) if found else set()
    return Coverage(
        hits_by_source=dict(sorted(hits.items())),
        eligible_by_source={source: len(ids) for source, ids in sorted(kept.items())},
        overlap=[
            SourceOverlap(sources=[a, b], both=len(kept[a] & kept[b]))
            for a, b in combinations(sorted(kept), 2)
        ],
        estimate=estimate(kept),
        unscreened=len(every - screened),
    )


def search_coverage(
    search_log: list[dict[str, Any]],
    screening: list[dict[str, Any]],
    protocols: list[dict[str, Any]] | None = None,
) -> list[RoundCoverage]:
    """The coverage of the search after each round, counting the log entries of that round and
    the ones before it, with the coverage of each cell whose search strings ran. A cell is known
    from ``protocols`` (every version): a string belongs to the cell whose terms composed it."""
    eligible = {s["record_id"] for s in screening if s["include"]}
    screened = {s["record_id"] for s in screening}
    composed = query_cells(protocols or [])
    order = list(dict.fromkeys(cell for cells in composed.values() for cell in cells))
    rounds: list[RoundCoverage] = []
    for number in sorted({entry["round"] for entry in search_log}):
        entries = [entry for entry in search_log if entry["round"] <= number]
        by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in entries:
            for cell in composed.get(entry["query"].lower(), []):
                by_cell.setdefault(cell, []).append(entry)
        cells = [
            CellCoverage(
                exposure=exposure,
                outcome=outcome,
                **dict(_coverage(by_cell[(exposure, outcome)], eligible, screened)),
            )
            for exposure, outcome in order
            if (exposure, outcome) in by_cell
        ]
        rounds.append(
            RoundCoverage(round=number, cells=cells, **dict(_coverage(entries, eligible, screened)))
        )
    return rounds
