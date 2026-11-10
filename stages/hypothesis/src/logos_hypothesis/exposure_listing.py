"""Every dictionary column that could be an exposure, and what became of it.

Code reads the dictionary and the findings of the snapshot, never a data row. Each column has one
state: named by a selected hypothesis, a candidate that no selected hypothesis names, or left out
with a reason that is a dictionary fact (a key, an outcome of the question, measured after the
outcome, a near copy of an outcome, flagged as possible leakage). A column whose row lacks the fact
a reason needs is a candidate. The list creates no hypothesis and drops none: the test family is
the selection and nothing else."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from logos_contract.handoff_dataset import NEAR_COPY, Timeline

from logos_hypothesis.coverage import EXPOSURE_ROLES, leaking

NAMED, CANDIDATE, LEFT_OUT = "named", "candidate", "left_out"
#: The roles that put a column on the list; a filter, a date or free text is not a candidate.
#: A row with no role is listed: nothing says it is not one.
LISTED_ROLES = (*EXPOSURE_ROLES, "key", "outcome", None)
FULL_LIST_NOTE = "The full list is in the published record."


def near_copies(snapshot: dict[str, Any], outcomes: Collection[str]) -> dict[str, str]:
    """The columns that a ``near_copy`` finding pairs with an outcome, each with the outcome it
    copies."""
    found: dict[str, str] = {}
    for finding in snapshot.get("findings") or []:
        pair = list(finding.get("columns") or []) if finding.get("check_id") == NEAR_COPY else []
        if len(pair) != 2:
            continue
        for column, other in ((pair[0], pair[1]), (pair[1], pair[0])):
            if other in outcomes and column not in outcomes:
                found.setdefault(column, other)
    return found


def build(
    snapshot: dict[str, Any], selected: list[dict[str, Any]], outcomes: Collection[str]
) -> list[dict[str, str]]:
    """One ``{column, state, why}`` per listed column, in dictionary order. ``why`` is empty unless
    the column is left out. ``outcomes`` are the columns the question names as outcomes."""
    named = {c for h in selected for c in (*h["variables"]["exposure"], *h["variables"]["outcome"])}
    rows = snapshot.get("dictionary") or []
    outcome_columns = (
        set(outcomes)
        | {str(r["column"]) for r in rows if r.get("role") == "outcome" and "column" in r}
        | {c for h in selected for c in h["variables"]["outcome"]}
    )
    copies = near_copies(snapshot, outcome_columns)
    flagged = leaking(snapshot)
    timeline = Timeline.of_snapshot(snapshot)
    found = []
    for row in rows:
        if "column" not in row or row.get("role") not in LISTED_ROLES:
            continue
        column = str(row["column"])
        why = ""
        if column in named:
            state = NAMED
        else:
            if row.get("role") == "key":
                why = "a key"
            elif column in outcome_columns:
                why = "an outcome of the question"
            elif timeline.after_any(column, outcome_columns):
                why = "measured after the outcome"
            elif column in copies:
                why = f"a near copy of the outcome {copies[column]}"
            elif column in flagged:
                why = "flagged as possible leakage"
            state = LEFT_OUT if why else CANDIDATE
        found.append({"column": column, "state": state, "why": why})
    return found


def _names(items: list[str], limit: int) -> tuple[str, bool]:
    """The first items that fit in ``limit`` characters, and whether some were cut."""
    shown: list[str] = []
    size = 0
    for item in items:
        size += len(item) + 2
        if size > limit:
            break
        shown.append(item)
    cut = len(items) - len(shown)
    return ", ".join(shown) + (f", and {cut} more" if cut and shown else ""), bool(cut)


def _by_reason(entries: list[dict[str, str]]) -> list[tuple[str, list[str]]]:
    grouped: dict[str, list[str]] = {}
    for e in entries:
        grouped.setdefault(e["why"], []).append(e["column"])
    return list(grouped.items())


def question_lines(entries: list[dict[str, str]], limit: int) -> list[str]:
    """The lines of the researcher's question: the candidates no selected hypothesis tests and the
    columns left out with their reasons. Each name list is cut at ``limit`` characters; a cut or a
    zero limit shows counts and the first names, and says where the full list is."""
    untested = [e["column"] for e in entries if e["state"] == CANDIDATE]
    left = [e for e in entries if e["state"] == LEFT_OUT]
    lines: list[str] = []
    cut = False
    if untested:
        text, was_cut = _names(untested, limit)
        cut |= was_cut or not text
        lines.append(f"Could be an exposure, not tested ({len(untested)}): {text or 'not shown'}")
    if left:
        parts = []
        for why, names in _by_reason(left):
            text, was_cut = _names(names, limit)
            cut |= was_cut or not text
            parts.append(f"{why} ({len(names)}): {text or 'not shown'}")
        lines.append(f"Left out by code ({len(left)}): " + "; ".join(parts))
    if cut:
        lines.append(FULL_LIST_NOTE)
    return lines


def record_lines(entries: list[dict[str, str]]) -> list[str]:
    """The full list in words for the published record."""
    if not entries:
        return []
    named = [e["column"] for e in entries if e["state"] == NAMED]
    untested = [e["column"] for e in entries if e["state"] == CANDIDATE]
    left = [e for e in entries if e["state"] == LEFT_OUT]
    lines = [
        f"Columns that could be an exposure: {len(entries)}. Code lists them from the dictionary; "
        "it adds no hypothesis and drops none."
    ]
    lines.append(f"Named by a selected hypothesis ({len(named)}): {', '.join(named) or 'none'}.")
    lines.append(
        f"Candidates no selected hypothesis names ({len(untested)}): "
        f"{', '.join(untested) or 'none'}."
    )
    if left:
        lines.append(
            f"Left out by code ({len(left)}): "
            + "; ".join(f"{why}: {', '.join(names)}" for why, names in _by_reason(left))
            + "."
        )
    return lines
