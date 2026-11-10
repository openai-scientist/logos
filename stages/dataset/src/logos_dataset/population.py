"""What the researcher is shown about who the question is about, before the stage ends: the counts
of the population the map names and the columns whose labels share a word with the question.

Every number is a count the card or the operation ``complete`` gave; a count that would name few
rows is not shown, and a label is a level the data card already lists."""

from __future__ import annotations

import re
from typing import Any

from logos_engine.harness import Workspace

from logos_dataset.card import listed_levels
from logos_dataset.derived import cleaned_card
from logos_dataset.workspace import population_counts, question_rows

#: Words of the question shorter than this say too little to match a label.
_MIN_WORD = 6
_COLUMNS_SHOWN = 3
_LEVELS_SHOWN = 3


def _stem(word: str) -> str:
    word = word.lower()
    return word[:-1] if word.endswith("s") else word


def _question_words(ws: Workspace) -> set[str]:
    """The stems of the words of the question that no other requirement already names: a word of
    the exposure or the outcome would match the labels of their own columns."""
    rows = question_rows(ws)
    if not rows:
        return set()
    named = " ".join(
        f"{r['requirement']} {r.get('note') or ''}" for r in rows if r["kind"] != "population"
    )
    taken = {_stem(w) for w in re.findall(r"[A-Za-z]+", named)}
    words = {_stem(w) for w in re.findall(r"[A-Za-z]+", rows[0]["question"])}
    return {w for w in words if len(w) >= _MIN_WORD - 1 and w not in taken}


def _count(text: str, n: int | None) -> str:
    return f"{text} {n}" if n is not None else f"{text} (few rows)"


def _candidates(ws: Workspace) -> str | None:
    words = _question_words(ws)
    answering = {r["column"] for r in question_rows(ws) if r["kind"] != "population"}
    found: list[tuple[int, str, str]] = []
    for variable in cleaned_card(ws).get("variables", []):
        if variable["name"] in answering:  # a column that carries the answer says who nothing
            continue
        if variable.get("kind") not in ("single", "multi_response") or variable["type"] == "date":
            continue
        counts = {
            x["value"]: x.get("count")
            for x in variable["values"]
            if x["value"] in listed_levels(variable)
        }
        matching = [v for v in counts if any(w in v.lower() for w in words)]
        if not matching:
            continue
        matching.sort(key=lambda v: (-(counts[v] or 0), v))
        shown = ", ".join(_count(v, counts[v]) for v in matching[:_LEVELS_SHOWN])
        more = len(matching) - _LEVELS_SHOWN
        found.append(
            (
                sum(counts[v] or 0 for v in matching),
                variable["name"],
                f"{variable['name']} ({shown}{f', and {more} more' if more > 0 else ''})",
            )
        )
    if not found:
        return None
    # the most rows first, then the name: the order of the columns of the file decides nothing
    found.sort(key=lambda x: (-x[0], x[1]))
    listed = "; ".join(text for _, _, text in found[:_COLUMNS_SHOWN])
    return f"Columns with a label from your question: {listed}."


def _population_line(row: dict[str, Any], counted: dict[str, Any]) -> str:
    rows, done, table = (counted[k] for k in ("n_population", "n_population_complete", "n_table"))
    who = f"Accepting confirms the question is about {row['column']} = {', '.join(row['levels'])}"
    if rows is None:
        return f"{who}: too few rows to show the count."
    kept = f"{done} of them complete on the question" if done is not None else "few complete"
    return f"{who}: {rows} of {table} rows of the table, {kept}; the table keeps every row."


def population_facts(ws: Workspace) -> list[str]:
    """One line for each population the map defines by its levels, and one for the columns whose
    labels share a word with the question, so the researcher can check the choice."""
    lines = [
        _population_line(r, counted)
        for r in question_rows(ws)
        if (counted := population_counts(ws, r))
    ]
    if candidates := _candidates(ws):
        lines.append(candidates)
    return lines
