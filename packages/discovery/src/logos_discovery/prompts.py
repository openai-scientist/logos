"""The two model calls of the search: the prompt of each and the check of its answer.

Every hard rule of a check is stated in the prompt of that call.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts.discovery import CandidateColumn, SearchBrief
from logos_engine import Trace
from logos_engine.structured import obj
from pydantic import BaseModel, Field

__all__ = [
    "BRIEF_SYSTEM",
    "FITS",
    "MAX_COLUMNS_SENT",
    "MAX_DESCRIPTION",
    "MAX_QUERY_WORDS",
    "SCREEN_SCHEMA",
    "SCREEN_SYSTEM",
    "ScreenItem",
    "Screened",
    "check_brief",
    "check_screen",
    "trim_sentences",
]

MAX_DESCRIPTION = 1000
MAX_COLUMNS_SENT = 200
MAX_QUERY_WORDS = 8
FITS = ("strong", "partial", "weak")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

BRIEF_SYSTEM = f"""\
You prepare a search for public datasets that could answer a research problem. You get the
problem as the researcher wrote it and, sometimes, a note. Answer with the search brief.

Rules:
- Name 2 to 6 concepts: the outcome, the exposure, and the main covariates. A concept is one
  thing the data must measure.
- When the task lists fixed concepts, use exactly those names: the same set, each name once, no
  other concept. Then the 2 to 6 count does not apply.
- Give each concept a short name, at least one synonym, and the variable names such data usually
  has (variable_hints), when you know them.
- Write 1 to 5 queries for a dataset search engine. Each query has 1 to {MAX_QUERY_WORDS}
  words and no operators.
- Fill unit, population, geography and years only when the problem states them. Otherwise leave
  them null. Never guess them.
"""

SCREEN_SYSTEM = """\
You screen public datasets against a search brief. You get the brief (its concepts) and a list of
datasets. Each dataset has an id, a title, a description, its repository, its access, its license,
its size and its column list (name and type). You see no data rows.

For every dataset answer once, with the same id:
- concept_columns: for each concept of the brief, the name of one column of this dataset that
  measures it, or null. Copy the column name exactly as listed. Use only the columns listed for
  that dataset. A dataset with no column list gets an empty object.
- fit: "strong" when the dataset measures the main concepts for a matching population; "partial"
  when it misses a concept or fits only in part; "weak" when it does not help. A dataset with no
  column list is never "strong".
- why: at most 2 sentences on why the dataset fits.
- limits: at most 2 sentences on what limits its use (population, years, missing concepts).
Answer every id you were sent, once. Do not add an id. Use only the concept names of the brief
as keys of concept_columns.
"""

_ITEM = obj(
    {
        "id": {"type": "string"},
        "concept_columns": {
            "type": "object",
            "additionalProperties": {"type": ["string", "null"]},
        },
        "fit": {"type": "string", "enum": list(FITS)},
        "why": {"type": "string"},
        "limits": {"type": "string"},
    },
    ["id", "concept_columns", "fit", "why", "limits"],
)
SCREEN_SCHEMA = obj({"hits": {"type": "array", "items": _ITEM}}, ["hits"])


class ScreenItem(BaseModel):
    concept_columns: dict[str, str | None]
    fit: str
    why: str
    limits: str = ""


class Screened(BaseModel):
    """The checked answer: items by hit id, the soft errors of kept items, the dropped hits."""

    items: dict[str, ScreenItem] = Field(default_factory=dict)
    notes: dict[str, list[str]] = Field(default_factory=dict)
    dropped: dict[str, str] = Field(default_factory=dict)


def trim_sentences(text: str, limit: int = 2) -> str:
    """The first ``limit`` sentences of ``text``."""
    parts = _SENTENCE_END.split(" ".join(text.split()))
    return " ".join(parts[:limit])


def check_brief(
    brief: SearchBrief, trace: Trace, *, concepts: Sequence[str] | None = None
) -> list[str]:
    """The problems of a brief. With fixed ``concepts`` it must name exactly those, each once."""
    problems = []
    if concepts is None:
        if not 2 <= len(brief.concepts) <= 6:
            problems.append(f"give 2 to 6 concepts, not {len(brief.concepts)}")
    else:
        given = [concept.name for concept in brief.concepts]
        if sorted(given) != sorted(concepts):
            problems.append(
                f"use exactly these concept names, each once: {', '.join(concepts)}; "
                f"you gave: {', '.join(given)}"
            )
    for query in brief.queries:
        if not 1 <= len(query.split()) <= MAX_QUERY_WORDS:
            problems.append(f"query {query!r} must have 1 to {MAX_QUERY_WORDS} words")
    return problems


def check_screen(
    args: dict[str, Any],
    trace: Trace,
    *,
    columns: Mapping[str, Sequence[CandidateColumn]],
    concepts: Sequence[str],
) -> tuple[Screened | None, list[str]]:
    """Check an answer against the ids sent (``columns`` by id) and the brief's concept names.

    A column the hit does not list becomes null, and a hit with no columns is capped at
    "partial"; both go to ``notes``. The other broken items are problems, sent back for repair.
    On the last try the valid items are kept and the others are dropped.
    """
    raw = args.get("hits")
    if not isinstance(raw, list):
        return None, ["hits must be a list with one entry per dataset id"]
    errors: dict[str, list[str]] = {}
    general: list[str] = []
    items: dict[str, ScreenItem] = {}
    notes: dict[str, list[str]] = {}
    answered: set[str] = set()
    for entry in raw:
        hit_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(hit_id, str) or hit_id not in columns:
            general.append(f"id {json.dumps(hit_id)} was not sent; answer only the ids sent")
            continue
        if hit_id in answered:
            errors.setdefault(hit_id, []).append("answered more than once")
            continue
        answered.add(hit_id)
        item, found, soft = _check_item(entry, [c.name for c in columns[hit_id]], concepts)
        if found:
            errors.setdefault(hit_id, []).extend(found)
        elif item is not None:
            items[hit_id] = item
            if soft:
                notes[hit_id] = soft
    for hit_id in columns:
        if hit_id not in answered:
            errors.setdefault(hit_id, []).append("no answer")
    for hit_id in errors:
        items.pop(hit_id, None)
        notes.pop(hit_id, None)
    problems = general + [f"{hit_id}: {'; '.join(found)}" for hit_id, found in errors.items()]
    if not problems:
        return Screened(items=items, notes=notes), []
    if trace.final and items:
        dropped = {hit_id: "; ".join(found) for hit_id, found in errors.items()}
        return Screened(items=items, notes=notes, dropped=dropped), []
    return None, problems


def _check_item(
    entry: dict[str, Any], names: list[str], concepts: Sequence[str]
) -> tuple[ScreenItem | None, list[str], list[str]]:
    problems: list[str] = []
    soft: list[str] = []
    given = entry.get("concept_columns")
    if not isinstance(given, dict):
        given = {}
        problems.append("concept_columns must be an object")
    unknown = [key for key in given if key not in concepts]
    if unknown:
        problems.append(f"concept_columns has keys that are not concepts: {', '.join(unknown)}")
    fit = entry.get("fit")
    if fit not in FITS:
        problems.append(f"fit must be one of {', '.join(FITS)}")
    why = entry.get("why")
    if not isinstance(why, str) or not why.strip():
        problems.append("why must be a non-empty string")
    limits = entry.get("limits", "")
    if not isinstance(limits, str):
        problems.append("limits must be a string")
    if problems:
        return None, problems, []
    mapped: dict[str, str | None] = {}
    for concept in concepts:
        column = given.get(concept)
        if column is not None and (not isinstance(column, str) or column not in names):
            soft.append(f"column {column!r} for {concept!r} is not in the dataset's columns")
            column = None
        mapped[concept] = column
    if not names:
        mapped = {}
        if fit == "strong":
            soft.append("the dataset lists no columns, so its fit is lowered to partial")
            fit = "partial"
    return (
        ScreenItem(
            concept_columns=mapped,
            fit=fit,
            why=trim_sentences(why),
            limits=trim_sentences(limits),
        ),
        [],
        soft,
    )
