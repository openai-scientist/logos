"""The two model calls of the search: the prompt of each and the check of its answer.

Each call is a declared call (``CallSpec``). Its hard rules are ``HarnessRule`` records: the
prompt prints each one word for word and the same record checks the answer, so what the model is
told and what code refuses cannot differ.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract.artifacts.discovery import CandidateColumn, SearchBrief
from logos_engine import Trace
from logos_engine.harness import CallSpec, HarnessRule
from logos_engine.structured import obj
from pydantic import BaseModel, Field

__all__ = [
    "BRIEF_SYSTEM",
    "FITS",
    "MAX_COLUMNS_SENT",
    "MAX_DESCRIPTION",
    "MAX_QUERY_WORDS",
    "SCREEN_CALL",
    "SCREEN_SCHEMA",
    "SCREEN_SYSTEM",
    "ScreenAnswer",
    "ScreenItem",
    "Screened",
    "brief_call",
    "check_screen",
    "trim_sentences",
]

MAX_DESCRIPTION = 1000
MAX_COLUMNS_SENT = 200
MAX_QUERY_WORDS = 8
FITS = ("strong", "partial", "weak")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

BRIEF_SYSTEM = """\
You prepare a search for public datasets that could answer a research problem. You get the
problem as the researcher wrote it and, sometimes, a note. Answer with the search brief.

- Name the outcome, the exposure, and the main covariates as concepts. A concept is one thing the
  data must measure.
- When the task lists fixed concepts, use exactly those names: the same set, each name once, no
  other concept.
- Give each concept a short name, at least one synonym, and the variable names such data usually
  has (variable_hints), when you know them.
- Write 1 to 5 queries for a dataset search engine, with no operators.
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


def _few_concepts(brief: SearchBrief) -> str | None:
    if not 2 <= len(brief.concepts) <= 6:
        return f"give 2 to 6 concepts, not {len(brief.concepts)}"
    return None


def _long_query(brief: SearchBrief) -> str | None:
    bad = [q for q in brief.queries if not 1 <= len(q.split()) <= MAX_QUERY_WORDS]
    if bad:
        return "; ".join(f"query {q!r} must have 1 to {MAX_QUERY_WORDS} words" for q in bad)
    return None


def _not_the_fixed_concepts(concepts: Sequence[str]) -> Callable[[SearchBrief], str | None]:
    def check(brief: SearchBrief) -> str | None:
        given = [concept.name for concept in brief.concepts]
        if sorted(given) != sorted(concepts):
            return (
                f"use exactly these concept names, each once: {', '.join(concepts)}; "
                f"you gave: {', '.join(given)}"
            )
        return None

    return check


#: The fewest words of a private title the brief rule holds back: one word alone is a topic.
_TITLE_WORDS = 2


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[\W_]+", text.casefold()) if w]


def _quotes_the_title(title: str) -> Callable[[SearchBrief], str | None]:
    """The rule that keeps the title of the researcher's own dataset out of every text that
    leaves the machine: the queries, and the synonyms the second pass searches."""
    held = " ".join(_words(title))

    def check(brief: SearchBrief) -> str | None:
        sent = [*brief.queries, *(s for c in brief.concepts for s in c.synonyms)]
        bad = [text for text in sent if f" {held} " in f" {' '.join(_words(text))} "]
        if bad:
            return "these name the researcher's own dataset: " + "; ".join(repr(t) for t in bad)
        return None

    return check


def brief_call(concepts: Sequence[str] | None, private_title: str | None = None) -> CallSpec:
    """The call that writes the search brief. With fixed ``concepts`` the brief must name exactly
    those, each once, and the 2 to 6 count does not apply. With ``private_title`` (the title of
    the researcher's own dataset, of at least two words) no query or synonym may hold it: they
    are sent to public repositories."""
    if concepts is None:
        count = HarnessRule(
            "Name 2 to 6 concepts.", _few_concepts, "name the outcome, the exposure and covariates"
        )
    else:
        count = HarnessRule(
            f"Name exactly these concepts, each once: {', '.join(concepts)}.",
            _not_the_fixed_concepts(concepts),
            "use those names and no other",
        )
    words = HarnessRule(
        f"Each query has 1 to {MAX_QUERY_WORDS} words.", _long_query, "shorten the query"
    )
    rules = [count, words]
    if private_title and len(_words(private_title)) >= _TITLE_WORDS:
        rules.append(
            HarnessRule(
                "No query or synonym names the researcher's own dataset by its title.",
                _quotes_the_title(private_title),
                "describe the data by its concepts, not by the dataset's title",
            )
        )
    return CallSpec(
        "discover.brief",
        tuple(rules),
        "the search stops with an error: nothing can be searched without a brief",
        optional=False,
    )


# -- the screen -----------------------------------------------------------------------------

_SHAPE, _IDS, _KEYS, _FIT = "shape", "ids", "keys", "fit"
Problem = tuple[str, str]  # (the kind of rule it breaks, what is wrong)


@dataclass(frozen=True)
class ScreenAnswer:
    """What the rules of the screen check: the answer as the model gave it, the columns each hit
    id was sent with and the concept names of the brief."""

    args: dict[str, Any]
    columns: Mapping[str, Sequence[CandidateColumn]]
    concepts: Sequence[str]


@dataclass
class _Read:
    general: list[Problem]
    errors: dict[str, list[Problem]]
    items: dict[str, ScreenItem]
    notes: dict[str, list[str]]


def _read(answer: ScreenAnswer) -> _Read:
    """Read the answer once: the broken items with what is wrong, the valid items and their soft
    notes. The rules and ``check_screen`` both start here, so they cannot disagree."""
    raw = answer.args.get("hits")
    if not isinstance(raw, list):
        return _Read([(_IDS, "hits must be a list with one entry per dataset id")], {}, {}, {})
    read = _Read([], {}, {}, {})
    answered: set[str] = set()
    for entry in raw:
        hit_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(hit_id, str) or hit_id not in answer.columns:
            text = f"id {json.dumps(hit_id)} was not sent; answer only the ids sent"
            read.general.append((_IDS, text))
            continue
        if hit_id in answered:
            read.errors.setdefault(hit_id, []).append((_IDS, "answered more than once"))
            continue
        answered.add(hit_id)
        names = [c.name for c in answer.columns[hit_id]]
        item, found, soft = _check_item(entry, names, answer.concepts)
        if found:
            read.errors.setdefault(hit_id, []).extend(found)
        elif item is not None:
            read.items[hit_id] = item
            if soft:
                read.notes[hit_id] = soft
    for hit_id in answer.columns:
        if hit_id not in answered:
            read.errors.setdefault(hit_id, []).append((_IDS, "no answer"))
    for hit_id in read.errors:
        read.items.pop(hit_id, None)
        read.notes.pop(hit_id, None)
    return read


def _problems(answer: ScreenAnswer, kind: str) -> str | None:
    read = _read(answer)
    found = [text for rule, text in read.general if rule == kind]
    for hit_id, errors in read.errors.items():
        found += [f"{hit_id}: {text}" for rule, text in errors if rule == kind]
    return "; ".join(found) or None


def _ids_problem(answer: ScreenAnswer) -> str | None:
    return _problems(answer, _IDS)


def _keys_problem(answer: ScreenAnswer) -> str | None:
    return _problems(answer, _KEYS)


def _fit_problem(answer: ScreenAnswer) -> str | None:
    return _problems(answer, _FIT)


def _shape_problem(answer: ScreenAnswer) -> str | None:
    return _problems(answer, _SHAPE)


SCREEN_RULES = (
    HarnessRule(
        "Answer every id you were sent, once. Do not add an id.",
        _ids_problem,
        "answer each id sent, exactly once",
    ),
    HarnessRule(
        "Use only the concept names of the brief as keys of concept_columns.",
        _keys_problem,
        "use the concept names of the brief",
    ),
    HarnessRule(
        f"fit is one of {', '.join(FITS)}.", _fit_problem, f"give fit as one of {', '.join(FITS)}"
    ),
    HarnessRule(
        "concept_columns is an object, why is a non-empty string and limits is a string.",
        _shape_problem,
        "give each field in its form",
    ),
)
#: The call that screens the hits. A screen that gives no answer leaves its hits out and adds a gap.
SCREEN_CALL = CallSpec(
    "discover.screen",
    SCREEN_RULES,
    "the hits of the screen stay out of the list and one gap says why",
    optional=False,
)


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
    read = _read(ScreenAnswer(args, columns, concepts))
    problems = [text for _, text in read.general] + [
        f"{hit_id}: {'; '.join(text for _, text in found)}" for hit_id, found in read.errors.items()
    ]
    if not problems:
        return Screened(items=read.items, notes=read.notes), []
    if trace.final and read.items:
        dropped = {
            hit_id: "; ".join(text for _, text in found) for hit_id, found in read.errors.items()
        }
        return Screened(items=read.items, notes=read.notes, dropped=dropped), []
    return None, problems


def _check_item(
    entry: dict[str, Any], names: list[str], concepts: Sequence[str]
) -> tuple[ScreenItem | None, list[Problem], list[str]]:
    problems: list[Problem] = []
    soft: list[str] = []
    given = entry.get("concept_columns")
    if not isinstance(given, dict):
        given = {}
        problems.append((_SHAPE, "concept_columns must be an object"))
    unknown = [key for key in given if key not in concepts]
    if unknown:
        problems.append(
            (_KEYS, f"concept_columns has keys that are not concepts: {', '.join(unknown)}")
        )
    fit = entry.get("fit")
    if fit not in FITS:
        problems.append((_FIT, f"fit must be one of {', '.join(FITS)}"))
    why = entry.get("why")
    if not isinstance(why, str) or not why.strip():
        problems.append((_SHAPE, "why must be a non-empty string"))
    limits = entry.get("limits", "")
    if not isinstance(limits, str):
        problems.append((_SHAPE, "limits must be a string"))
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
