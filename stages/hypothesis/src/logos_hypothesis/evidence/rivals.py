"""The explanations that compete with a hypothesis, checked by code.

A model names the rivals of each hypothesis from a closed list (``RivalKind``); each rival names
columns of the dictionary or stored cards, and exactly one names neither: the explanation the
table cannot measure. The rules of the answer are ``ToolRule`` objects, so the words the model
reads (``SYSTEM``) and the checks code runs are the same list. Whether the table can tell a rival
from the hypothesis is decided here by code, from the kind, the columns and the timeline; a model
never says it. The stage never says which rival is right."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff import RivalKind
from logos_contract.handoff_dataset import Timeline
from logos_engine.harness.tool_rules import ToolRule, describe
from pydantic import BaseModel, Field

from logos_hypothesis.framing import RULE

#: The workspace object of the rivals: one record per hypothesis id.
RIVALS = "rivals"
KINDS = tuple(kind.value for kind in RivalKind)
_DIGIT = re.compile(r"\d")
#: What each kind says, in the words of the prompt and the question.
KIND_WORDS = {
    RivalKind.direct_effect: "another column acts on the outcome directly",
    RivalKind.confounder: "a cause of both the exposure and the outcome",
    RivalKind.reverse_order: "the outcome comes first and shapes the exposure",
    RivalKind.selection: "who is in the table depends on the exposure and the outcome",
    RivalKind.measurement_error: "a column measures its concept badly",
    RivalKind.mediator: "the exposure acts through a third column",
}


class RivalAnswer(BaseModel):
    kind: str = Field(description=f"One of: {', '.join(KINDS)}.")
    statement: str = Field(description="The explanation in one plain sentence, with no number.")
    columns: list[str] = Field(
        default_factory=list, description="Dictionary columns the explanation names."
    )
    card_ids: list[str] = Field(
        default_factory=list, description="Cards of the task the explanation rests on."
    )


class EntryAnswer(BaseModel):
    hypothesis_id: str
    rivals: list[RivalAnswer]
    not_confounders: list[str] = Field(
        default_factory=list,
        description="Each candidate confounder column of the hypothesis that you judge is not a "
        "cause of both the exposure and the outcome.",
    )


class RivalsAnswer(BaseModel):
    entries: list[EntryAnswer]


@dataclass(frozen=True)
class Entry:
    """One entry of the answer with what it is checked against."""

    answer: EntryAnswer
    columns: frozenset[str]  # the dictionary columns
    cards: frozenset[str]  # the stored cards of the task


@dataclass(frozen=True)
class Considered:
    """One entry with the candidate confounder columns code listed for its hypothesis."""

    answer: EntryAnswer
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    answer: RivalsAnswer
    ids: tuple[str, ...]  # the hypothesis ids of the task


def _ids_problem(subject: Answer) -> str | None:
    given = [e.hypothesis_id for e in subject.answer.entries]
    missing = [i for i in subject.ids if i not in given]
    extra = sorted({i for i in given if i not in subject.ids})
    twice = sorted({i for i in given if given.count(i) > 1})
    parts = [
        *([f"no entry for {', '.join(missing)}"] if missing else []),
        *([f"{', '.join(extra)} is not a hypothesis of the task"] if extra else []),
        *([f"{', '.join(twice)} has more than one entry"] if twice else []),
    ]
    return "; ".join(parts) or None


def _count_problem(subject: Entry) -> str | None:
    found = subject.answer.rivals
    n = len(found) + (0 if any(unmeasured(r.columns, r.card_ids) for r in found) else 1)
    return None if 2 <= n <= 4 else f"{subject.answer.hypothesis_id} has {n} rivals"


def _kind_problem(subject: Entry) -> str | None:
    bad = sorted({r.kind for r in subject.answer.rivals if r.kind not in KINDS})
    return f"{subject.answer.hypothesis_id}: {', '.join(bad)} is not a kind" if bad else None


def _column_problem(subject: Entry) -> str | None:
    bad = sorted({c for r in subject.answer.rivals for c in r.columns} - subject.columns)
    if not bad:
        return None
    return f"{subject.answer.hypothesis_id}: {', '.join(bad)} is not a column of the dictionary"


def _card_problem(subject: Entry) -> str | None:
    bad = sorted({c for r in subject.answer.rivals for c in r.card_ids} - subject.cards)
    return f"{subject.answer.hypothesis_id}: {', '.join(bad)} is not a card" if bad else None


def unmeasured(columns: list[str], card_ids: list[str]) -> bool:
    """Whether a rival names no column and no card: the line the table cannot measure."""
    return not columns and not card_ids


def _grounding_problem(subject: Entry) -> str | None:
    lines = sum(1 for r in subject.answer.rivals if unmeasured(r.columns, r.card_ids))
    if lines <= 1:
        return None
    return f"{subject.answer.hypothesis_id} has {lines} rivals with no column and no card"


def _coverage_problem(subject: Considered) -> str | None:
    entry = subject.answer
    named = {c for r in entry.rivals if r.kind == RivalKind.confounder.value for c in r.columns}
    rejected = set(entry.not_confounders)
    parts = []
    if both := sorted(named & rejected):
        parts.append(f"{', '.join(both)} is named a confounder and listed in not_confounders")
    if unjudged := [c for c in subject.candidates if c not in named | rejected]:
        parts.append(f"no judgment of the candidate confounders {', '.join(unjudged)}")
    return f"{entry.hypothesis_id}: {'; '.join(parts)}" if parts else None


def _statement_problem(subject: Entry) -> str | None:
    for rival in subject.answer.rivals:
        if not rival.statement.strip():
            return f"{subject.answer.hypothesis_id}: a statement is empty"
        if _DIGIT.search(rival.statement):
            return f"{subject.answer.hypothesis_id}: a statement holds a number"
    return None


ANSWER_RULES = (
    ToolRule(
        "Give one entry for each hypothesis id of the task, and no other id.",
        _ids_problem,
        "Write exactly one entry for each hypothesis id the task lists.",
    ),
)
ENTRY_RULES = (
    ToolRule(
        "Each entry holds two to four rivals, counting the line code adds when the entry has "
        "none that names no column and no card.",
        _count_problem,
        "Keep two to four rivals in each entry, counting the line code adds.",
    ),
    ToolRule(
        f"The kind of a rival is one of: {', '.join(KINDS)}.",
        _kind_problem,
        "Use one of the listed kinds.",
    ),
    ToolRule(
        "Every column a rival names is a column of the dictionary of the task.",
        _column_problem,
        "Name only columns the task lists, or move the rival to the line the table cannot measure.",
    ),
    ToolRule(
        "Every card a rival cites is a card of the task.",
        _card_problem,
        "Cite only card ids the task lists.",
    ),
    ToolRule(
        "At most one rival of each entry names no column and no card: the explanation the table "
        "cannot measure, which code adds when the entry has none; every other rival names a "
        "column or a card.",
        _grounding_problem,
        "Keep at most one line for what no column measures, and give every other rival a column "
        "or a card.",
    ),
    ToolRule(
        "A statement is one plain sentence and holds no number.",
        _statement_problem,
        "Write the statement as a sentence without any digit.",
    ),
)

#: The rule that every candidate confounder is judged once. A miss is a finding on the record, and
#: the rivals the model named are kept: a list judged in part still names more than none.
COVERAGE_RULES = (
    ToolRule(
        "Judge each column of candidate_confounders once: name it in a rival of kind confounder "
        "(one such rival may name several columns) or list it in not_confounders, never both.",
        _coverage_problem,
        "Put each candidate column either in a confounder rival or in not_confounders.",
    ),
)

_PROSE = f"""\
You name the explanations that compete with each hypothesis of the task: what else would produce
the same pattern in the table. Code checks every rival, decides whether the table can tell it
from the hypothesis and never says which one is right; you do not judge that either. The task
gives each hypothesis (its id, statement, exposure and outcome columns, prediction and the
surprise code found in it, if any), the columns of the dictionary and the stored cards.

The kinds: {"; ".join(f"{k.value}: {w}" for k, w in KIND_WORDS.items())}.
A confounder, a direct effect, a mediator or a selection names the columns that measure it; a
reverse order names the exposure and outcome columns; a measurement error names a second column
that measures the same concept when one exists. Cite a card when a study names the explanation.
Each hypothesis lists candidate_confounders: the columns the timeline places no later than its
exposure that could be a third variable. Code lists them; whether each is a cause of both is
yours to judge, from what the column means. A column fixed at the same time as the exposure or
later may be a mediator rather than a confounder.
Answer by calling finish with entries."""

SYSTEM = f"{describe(_PROSE, (*ANSWER_RULES, *ENTRY_RULES, *COVERAGE_RULES))}\n\n{RULE}"


def answer_problems(answer: RivalsAnswer, ids: list[str]) -> list[str]:
    """Every rule the whole answer breaks, in the words the model reads."""
    return [p for rule in ANSWER_RULES if (p := rule.check(Answer(answer, tuple(ids))))]


def entry_problems(entry: EntryAnswer, columns: set[str], cards: set[str]) -> list[str]:
    """Every rule one entry breaks, in the words the model reads."""
    subject = Entry(entry, frozenset(columns), frozenset(cards))
    return [p for rule in ENTRY_RULES if (p := rule.check(subject))]


def coverage_problems(entry: EntryAnswer, candidates: list[str]) -> list[str]:
    """Whether the entry judges each candidate confounder once, in the words the model reads."""
    subject = Considered(entry, tuple(candidates))
    return [p for rule in COVERAGE_RULES if (p := rule.check(subject))]


def candidates(
    h: dict[str, Any], dictionary: dict[str, dict[str, Any]], timeline: Timeline
) -> list[str]:
    """The columns that could confound ``h`` by when they were fixed: each column a third
    variable may be (``adjustable``) whose tier on the timeline, proposed or confirmed, is not
    later than the tier of every exposure column. Empty when an exposure column has no tier:
    the timeline then cannot bound the list, and no column is asked for."""

    def tier(column: str) -> int | None:
        claim = timeline.columns.get(column)
        if claim is None or claim.value is None:
            return None
        return timeline.tiers.index(str(claim.value))

    exposure = [tier(c) for c in h["variables"]["exposure"]]
    if not exposure or any(t is None for t in exposure):
        return []
    latest = min(t for t in exposure if t is not None)
    return [
        c
        for c in dictionary
        if adjustable(c, h, dictionary) and (t := tier(c)) is not None and t <= latest
    ]


# -- telling a rival from the hypothesis ----------------------------------------------------------

#: The kinds whose columns code adjusts for on the exploration rows.
ADJUSTED = (RivalKind.confounder.value, RivalKind.direct_effect.value)
#: Dictionary roles of a column code may adjust for. A dataset stage marks most columns other; an
#: exposure, an outcome and a key are never a third variable. A column that says who the question
#: is about (filter) may still be a common cause of the claim.
ADJUSTABLE_ROLES = frozenset({"covariate", "other", "filter"})
#: What a rival's note says when its check on the exploration rows was logged but gave no answer.
UNREAD = "; the check on the exploration rows could not be read"


def adjustable(column: str, h: dict[str, Any], dictionary: dict[str, dict[str, Any]]) -> bool:
    """Whether ``column`` can stand as a third variable of hypothesis ``h``: a column of the
    dataset dictionary outside the claim whose role is covariate or other. A named confounder, a
    confounder rival and the columns code adjusts for all read this one rule. A column with no
    role is other, as the dataset stage reads it."""
    claim = {*h["variables"]["exposure"], *h["variables"]["outcome"]}
    row = dictionary.get(column)
    if row is None or column in claim:
        return False
    return (row.get("role") or "other") in ADJUSTABLE_ROLES


def adjusted_columns(
    rival: dict[str, Any], h: dict[str, Any], dictionary: dict[str, dict[str, Any]]
) -> list[str]:
    """The columns of ``rival`` that code adjusts for when it tells the rival from ``h``."""
    return [c for c in rival.get("columns") or [] if adjustable(c, h, dictionary)]


def distinguish(
    rival: dict[str, Any],
    h: dict[str, Any],
    timeline: Timeline,
    dictionary: dict[str, dict[str, Any]],
) -> tuple[bool, str]:
    """Whether the table can tell ``rival`` from hypothesis ``h``, and why in one line. Code
    decides from the kind, the columns the rival names, their dictionary roles and the confirmed
    time order."""
    exposure, outcome = h["variables"]["exposure"], h["variables"]["outcome"]
    own = {*exposure, *outcome}
    others = [c for c in rival.get("columns") or [] if c not in own]
    kind = rival["kind"]
    if unmeasured(rival.get("columns") or [], rival.get("card_ids") or []):
        return (
            False,
            "cannot be measured: no column holds it; only a sensitivity analysis bounds it",
        )
    if not rival.get("columns"):
        return False, "rests on stored cards only; no column of the table holds it"
    ordered = all(timeline.precedes(e, o) for e in exposure for o in outcome)
    if kind in ADJUSTED:
        if adjust := adjusted_columns(rival, h, dictionary):
            return True, f"adjusting for {', '.join(adjust)} tells it apart"
        return False, (
            "names no column beside the exposure and the outcome to adjust for (only a column "
            "whose role is covariate or other is one)"
        )
    if kind == RivalKind.reverse_order.value:
        if ordered:
            return True, "a confirmed time order puts the exposure before the outcome"
        return False, "no confirmed time order, so the claim stays an association"
    if kind == RivalKind.mediator.value:
        if (
            others
            and ordered
            and all(
                timeline.precedes(e, m) and timeline.precedes(m, o)
                for e in exposure
                for o in outcome
                for m in others
            )
        ):
            return True, "a confirmed time order places the mediator between them"
        return False, "the table cannot tell them apart without a confirmed time order"
    if kind == RivalKind.selection.value:
        if others:
            return True, f"a sensitivity analysis on {', '.join(others)} bounds it"
        return False, "a limit of the study: no column says who is left out"
    if kind == RivalKind.measurement_error.value:
        if others:
            return True, f"{', '.join(others)} measures the concept a second way"
        return False, "cannot be measured: no second column measures the concept"
    return False, "the table cannot tell them apart"


#: The rival no column of the table measures, in the words code writes it.
UNMEASURED_LINE = {
    "kind": RivalKind.confounder.value,
    "statement": "A cause of both that no column of the table measures may produce the relation.",
    "columns": [],
    "card_ids": [],
}


def with_line(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``found`` with the line the table cannot measure added when no rival of it is that line."""
    if any(unmeasured(r.get("columns") or [], r.get("card_ids") or []) for r in found):
        return found
    return [*found, dict(UNMEASURED_LINE)]


def by_code(h: dict[str, Any]) -> list[dict[str, Any]]:
    """The rivals code writes when no answer of a model passed its checks: the reverse order of
    the hypothesis's own columns and the cause of both that no column measures."""
    columns = [*h["variables"]["exposure"], *h["variables"]["outcome"]]
    reverse = {
        "kind": RivalKind.reverse_order.value,
        "statement": "The outcome may come first and shape the exposure.",
        "columns": columns,
        "card_ids": [],
    }
    return with_line([reverse])


# -- what the researcher reads --------------------------------------------------------------------


def line(record: dict[str, Any] | None) -> str:
    """The rivals of one hypothesis in a few words for the selection question; empty without a
    record."""
    if not record:
        return ""
    parts = []
    for rival in record["rivals"]:
        named = ", ".join(rival.get("columns") or []) or "no column"
        if not rival["distinguishable"]:
            told = "it cannot"
        elif rival["kind"] in ADJUSTED and (
            not rival.get("scan_id") or UNREAD in rival.get("distinguishing_note", "")
        ):
            told = "the table could tell it apart, not checked on it yet"
        else:
            told = "the table can tell it apart"
        parts.append(f"{rival['kind'].replace('_', ' ')} ({named}; {told})")
    text = f" Rivals: {'; '.join(parts)}."
    if record.get("surprise"):
        text += f" Surprise: {'; '.join(record['surprise'])}."
    return text
