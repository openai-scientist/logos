"""What the dataset stage published about where the data came from and what the table looks like:
the origin the researcher stated, the profile of the columns on the exploration rows, the verdict
on how well the table fits the question and the outcome of a search for public data. Every reader
prints nothing, or one line saying it is not recorded, for a snapshot that holds none."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from management.research.package.common import (
    as_dict,
    as_list,
    is_number,
    num,
    plain,
)

NOT_STATED = "not stated by the researcher"
_STATS = (("mean", "mean"), ("sd", "SD"), ("min", "min"), ("p25", "Q1"), ("median", "median"))
_MORE_LEVELS = 6


def origin_rows(snapshot: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Each part of the origin and what the researcher said of it, in the order the stage
    publishes them."""
    parts = as_dict(as_dict(snapshot.get("origin")).get("parts"))
    return [(plain(k).capitalize(), str(v or NOT_STATED)) for k, v in parts.items()]


def unanswered_origin(snapshot: Mapping[str, Any]) -> list[str]:
    """The parts of the origin the researcher did not state."""
    parts = as_dict(as_dict(snapshot.get("origin")).get("parts"))
    return [plain(k) for k, v in parts.items() if not v or v == NOT_STATED]


def counted_line(split: Mapping[str, Any]) -> str | None:
    """What the counts of the split count, as the stage states it."""
    counted = as_dict(split.get("counted"))
    said = [
        f"{name}: {as_dict(item).get('counts')}, among {as_dict(item).get('among')}"
        for name, item in counted.items()
        if as_dict(item).get("counts")
    ]
    return "What the counts are. " + "; ".join(said) + "." if said else None


def _summary(column: Mapping[str, Any]) -> str:
    if "statistics" in column:
        stats = column.get("statistics")
        if not isinstance(stats, dict):
            return "too few numbers for a summary"
        said = [f"{label} {num(stats.get(k))}" for k, label in _STATS if is_number(stats.get(k))]
        if is_number(stats.get("p75")):
            said.append(f"Q3 {num(stats['p75'])}")
        if is_number(stats.get("max")):
            said.append(f"max {num(stats['max'])}")
        return ", ".join(said) or "no statistic recorded"
    levels = [x for x in as_list(column.get("levels")) if isinstance(x, dict)]
    if not levels:
        return "values not shown"
    shown = [
        f"{x.get('label')} ({num(x['count']) if x.get('count') is not None else 'withheld'})"
        for x in levels[:_MORE_LEVELS]
    ]
    more = len(levels) - len(shown) + int(column.get("levels_not_listed") or 0)
    return "; ".join(shown) + (f"; and {more} more" if more > 0 else "")


def profile_where(snapshot: Mapping[str, Any]) -> str:
    """On which rows the profile was computed, or why it was not."""
    profile = as_dict(snapshot.get("table_profile"))
    if not profile:
        return "No profile of the table is recorded."
    if profile.get("unavailable"):
        return f"The table could not be profiled: {profile['unavailable']}."
    rows = as_dict(profile.get("rows"))
    if rows.get("part") is None:
        return f"No profile was computed: {rows.get('reason') or 'no reason recorded'}."
    note = rows.get("note") or "no confirmation row is read"
    return (
        f"Profile of the columns on the {rows['part']} rows only ({num(rows.get('n'))} of "
        f"{num(rows.get('of_all_rows'))} rows); {note}."
    )


def profile_rows(snapshot: Mapping[str, Any], wanted: list[str]) -> list[tuple[str, ...]]:
    """One row per wanted column the profile holds: its kind, the share of empty cells and a
    summary."""
    columns = as_dict(as_dict(snapshot.get("table_profile")).get("columns"))
    rows = []
    for name in wanted:
        column = as_dict(columns.get(name))
        if not column:
            continue
        share = column.get("missing_share")
        kind, measure = column.get("kind"), column.get("measure")
        said = f"{plain(kind)} ({plain(measure)})" if kind and measure and kind != measure else None
        rows.append(
            (
                name,
                said or plain(kind or measure or "not recorded"),
                f"{share * 100:.1f}%" if is_number(share) else "not shown",
                _summary(column),
            )
        )
    return rows


def fitness_lines(snapshot: Mapping[str, Any]) -> list[str]:
    """The verdict on how well the whole table fits the question, its reasons and who accepted
    it; empty when the stage published none."""
    found = as_dict(snapshot.get("fitness_verdict"))
    if not found.get("verdict"):
        return []
    accepted = (
        f"accepted by the {found['accepted_by']}" if found.get("accepted_by") else "not accepted"
    )
    head = f"The table for the question: {plain(found['verdict'])} ({accepted})."
    return [head, *[str(x) for x in as_list(found.get("reasons"))]]


def search_line(snapshot: Mapping[str, Any]) -> str:
    """The outcome of the search for public data, in one line."""
    found = as_dict(snapshot.get("public_search"))
    searches = [s for s in as_list(found.get("searches")) if isinstance(s, dict)]
    if not searches and not found.get("imported"):
        return "No search for public data is recorded."
    outcomes = ", ".join(
        f"{plain(s.get('outcome'))}"
        + (f" ({len(as_list(s.get('found')))} candidates)" if as_list(s.get("found")) else "")
        for s in searches
    )
    imported = found.get("imported")
    took = imported if isinstance(imported, str) else "a dataset" if imported else "nothing"
    return (
        f"Search for public data: {len(searches)} search(es), outcome {outcomes or 'none'}; "
        f"imported: {took}."
    )
