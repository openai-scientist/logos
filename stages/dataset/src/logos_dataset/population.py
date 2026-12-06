"""What the researcher is shown and asked about who the question is about: the counts of the
population the map names and the columns whose labels share a word with the question. Code asks
which of those columns the question is about, and the answer, not the model, sets the population
row of the map.

The labels and the researcher's own question are all the match reads, so the question can be asked
before any map exists. Without a map code cannot tell which columns carry the exposure or the
outcome, so it leaves out a column whose name shares a word with the question; a map stored later
leaves out the columns it names, and an answer given before it stands while its choice is still
offered.

Every number is a count the card or the operation ``complete`` gave; a count that would name few
rows is not shown, and a label is a level the data card already lists."""

from __future__ import annotations

import re
from typing import Any

from logos_engine.harness import Workspace

from logos_dataset.card import listed_levels
from logos_dataset.derived import cleaned_card
from logos_dataset.workspace import is_exploring, population_counts, question_rows

#: Words of the question shorter than this say too little to match a label.
_MIN_WORD = 6
_COLUMNS_SHOWN = 3
_LEVELS_SHOWN = 3


def _stem(word: str) -> str:
    word = word.lower()
    return word[:-1] if word.endswith("s") else word


def question_of(ws: Workspace) -> str | None:
    """The question the population is asked about: the map's, and before a map the researcher's
    own. A run that looks for its own question has none before the map."""
    rows = question_rows(ws)
    if rows:
        return rows[0]["question"]
    asked = (ws.get("intent") or {}).get("objective")
    if is_exploring(ws) or not isinstance(asked, str):
        return None
    return asked.strip() or None


#: A word in any script: a Vietnamese word stays whole ("học"), so no piece of it matches a column.
_LETTERS = r"[^\W\d_]+"


def _question_words(question: str, rows: list[dict[str, Any]]) -> set[str]:
    """The stems of the words of the question that no other requirement already names: a word of
    the exposure or the outcome would match the labels of their own columns."""
    named = " ".join(
        f"{r['requirement']} {r.get('note') or ''}" for r in rows if r["kind"] != "population"
    )
    taken = {_stem(w) for w in re.findall(_LETTERS, named)}
    words = {_stem(w) for w in re.findall(_LETTERS, question)}
    return {w for w in words if len(w) >= _MIN_WORD - 1 and w not in taken}


#: A word of a column name this short says too little to tell that the column is the question's.
_MIN_NAME_WORD = 3


def _named_in(name: str, question: str) -> bool:
    """Whether a word of the column's name begins a word of the question or the other way round:
    ``RemoteWork`` and ``JobSat`` carry what "remote work" and "job satisfaction" ask about. Used
    before a map says which columns carry the answer."""
    pieces = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)
    heard = {_stem(w) for w in re.findall(_LETTERS, question)}
    return any(
        len(w) >= _MIN_NAME_WORD and (q.startswith(w) or w.startswith(q))
        for w in map(_stem, pieces)
        for q in heard
    )


def _count(text: str, n: int | None) -> str:
    return f"{text} {n}" if n is not None else f"{text} (few rows)"


def _matches(ws: Workspace) -> list[tuple[int, str, list[str], dict[str, int | None]]]:
    """The columns that list a label sharing a word with the question: the rows of their matching
    labels, the name, those labels and the count of each. The most rows first, then the name: the
    order of the columns of the file decides nothing."""
    question = question_of(ws)
    if question is None:
        return []
    return matches_in(cleaned_card(ws).get("variables", []), question, question_rows(ws))


def matches_in(
    variables: list[dict[str, Any]], question: str, rows: list[dict[str, Any]]
) -> list[tuple[int, str, list[str], dict[str, int | None]]]:
    """``_matches`` over the card entries ``variables`` for ``question``, with the requirements
    ``rows`` of a map (none before the map: then a column named like the question is left out)."""
    words = _question_words(question, rows)
    answering = {r["column"] for r in rows if r["kind"] != "population"}
    found: list[tuple[int, str, list[str], dict[str, int | None]]] = []
    for variable in variables:
        if variable["name"] in answering:  # a column that carries the answer says who nothing
            continue
        if not rows and _named_in(variable["name"], question):
            continue
        # a column of one answer per row says what a person is; one of several answers (what they
        # learn, read or do) shares a word with the question far more often than it says who
        if variable.get("kind") != "single" or variable["type"] == "date":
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
        found.append((sum(counts[v] or 0 for v in matching), variable["name"], matching, counts))
    found.sort(key=lambda x: (-x[0], x[1]))
    return found


def _candidates(ws: Workspace) -> str | None:
    found = []
    for _, name, matching, counts in _matches(ws)[:_COLUMNS_SHOWN]:
        shown = ", ".join(_count(v, counts[v]) for v in matching[:_LEVELS_SHOWN])
        more = len(matching) - _LEVELS_SHOWN
        found.append(f"{name} ({shown}{f', and {more} more' if more > 0 else ''})")
    if not found:
        return None
    return f"Columns with a label from your question: {'; '.join(found)}."


# -- the question to the researcher --------------------------------------------------------------

#: The workspace object that holds the answer to who the question is about.
ANSWER = "population_answer"
QUESTION = "Who is your question about?"
EVERYONE = "everyone"
EVERYONE_LABEL = "Everyone in the table"
#: The most labels offered: the researcher is shown three options and one is everyone.
_OFFERED = 2


def _level(value: str, n: int | None) -> str:
    return f"{value} ({n} rows)" if n is not None else f"{value} (few rows)"


def offers(ws: Workspace) -> list[dict[str, Any]]:
    """The labels the researcher is offered as who the question is about: the matching labels of
    the column whose matching labels hold the most rows, one label per option, the most rows first.
    A word of the question can sit in a label that says the opposite ("not primarily a developer"),
    so two labels are never one option; and a word shared by chance ("relate" in "not related to")
    is likelier in a column of its own, so no second column is offered. None while the run has no
    question and no data card."""
    return _offers(_matches(ws))


def offers_in(variables: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    """The offers before a map, for the card entries ``variables`` straight from the reading."""
    return _offers(matches_in(variables, question, []))


def _offers(found: list[tuple[int, str, list[str], dict[str, int | None]]]) -> list[dict[str, Any]]:
    if not found:
        return []
    _, name, matching, counts = found[0]
    return [
        {"id": f"c{i}", "column": name, "levels": [v], "label": f"{name} = {_level(v, counts[v])}"}
        for i, v in enumerate(matching[:_OFFERED], 1)
    ]


def key_of(offered: list[dict[str, Any]]) -> list[list[Any]]:
    """What identifies a set of offers: its columns and their labels, whatever the order."""
    return sorted([o["column"], sorted(o["levels"])] for o in offered)


def stands(stored: dict[str, Any] | None, offered: list[dict[str, Any]]) -> bool:
    """Whether the stored answer stands for ``offered``: it was given for these very offers, or it
    was given before the map (``early``) and its choice is still offered, or is everyone."""
    if stored is None:
        return False
    if stored["offered"] == key_of(offered):
        return True
    if not stored.get("early"):
        return False
    return stored["column"] is None or any(
        o["column"] == stored["column"] and o["levels"] == stored["levels"] for o in offered
    )


def pending(ws: Workspace) -> list[dict[str, Any]] | None:
    """The offers the researcher has not been asked about yet: none when no column matches the
    question or when the stored answer stands for these offers."""
    offered = offers(ws)
    if not offered:
        return None
    return None if stands(ws.get(ANSWER), offered) else offered


def asked(ws: Workspace) -> bool:
    """Whether the answer stored stands for the columns the question offers now."""
    return stands(ws.get(ANSWER), offers(ws))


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
    if not asked(ws) and (candidates := _candidates(ws)):  # an answered question needs no list
        lines.append(candidates)
    return lines
