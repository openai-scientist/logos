"""The explanations that compete with a hypothesis, checked by code.

A model names the rivals of each hypothesis from a closed list (``RivalKind``); each rival names
columns of the dictionary or stored cards, and exactly one names neither: the explanation the
table cannot measure. The rules of the answer are ``ToolRule`` objects, so the words the model
reads (``SYSTEM``) and the checks code runs are the same list. Whether the table can tell a rival
from the hypothesis is decided here by code, from the kind, the columns and the timeline; a model
never says it. The stage never says which rival is right."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff import RivalKind
from logos_contract.handoff_dataset import Timeline
from logos_contract.handoff_decisions import (
    Decision,
    ground_words,
    settled_order,
    unmeasured_causes,
)
from logos_contract.words import RIVAL_WORDS
from logos_engine.harness import prose_numbers
from logos_engine.harness.tool_rules import ToolRule, describe
from pydantic import BaseModel, Field

from logos_hypothesis.framing import RULE

#: The workspace object of the rivals: one record per hypothesis id.
RIVALS = "rivals"
KINDS = tuple(kind.value for kind in RivalKind)


class RivalAnswer(BaseModel):
    kind: str = Field(description=f"One of: {', '.join(KINDS)}.")
    statement: str = Field(description="The explanation in one plain sentence, with no number.")
    columns: list[str] = Field(
        default_factory=list, description="Dictionary columns the explanation names."
    )
    card_ids: list[str] = Field(
        default_factory=list, description="Cards of the task the explanation rests on."
    )
    grounds: list[str] = Field(
        default_factory=list,
        description="Ids of a finding or a lead of the object snapshot that the explanation "
        "rests on, when one does.",
    )
    prediction: str = Field(
        "",
        description="What the table would show if this explanation were true and the hypothesis "
        "were not, in one plain sentence, so a test can tell them apart: for example, if machine "
        "age masks the link, the unadjusted slope is near zero and the slope within age bands is "
        "positive.",
    )


class EntryAnswer(BaseModel):
    hypothesis_id: str
    rivals: list[RivalAnswer]


class RivalsAnswer(BaseModel):
    entries: list[EntryAnswer]


@dataclass(frozen=True)
class Entry:
    """One entry of the answer with what it is checked against."""

    answer: EntryAnswer
    columns: frozenset[str]  # the dictionary columns
    cards: frozenset[str]  # the stored cards of the task
    records: tuple[Decision, ...]  # the decision records held now
    exposure: tuple[str, ...]  # the exposure columns of the hypothesis the entry is for
    grounds: frozenset[str] | None = None  # the finding and lead ids; None checks none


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


def _ground_problem(subject: Entry) -> str | None:
    if subject.grounds is None:
        return None
    bad = sorted({g for r in subject.answer.rivals for g in r.grounds} - subject.grounds)
    return (
        f"{subject.answer.hypothesis_id}: {', '.join(bad)} is no finding or lead of the snapshot"
        if bad
        else None
    )


def unmeasured(columns: list[str], card_ids: list[str]) -> bool:
    """Whether a rival names no column and no card: the line the table cannot measure."""
    return not columns and not card_ids


def _grounding_problem(subject: Entry) -> str | None:
    lines = sum(1 for r in subject.answer.rivals if unmeasured(r.columns, r.card_ids))
    if lines <= 1:
        return None
    return f"{subject.answer.hypothesis_id} has {lines} rivals with no column and no card"


def _statement_problem(subject: Entry) -> str | None:
    for rival in subject.answer.rivals:
        if not rival.statement.strip():
            return f"{subject.answer.hypothesis_id}: a statement is empty"
        names = [*subject.columns, subject.answer.hypothesis_id]
        if not prose_numbers(rival.statement, names).ok:
            return f"{subject.answer.hypothesis_id}: a statement holds a number"
    return None


def after_exposure(records: Sequence[Decision], exposure: Sequence[str], column: str) -> bool:
    """Whether the records settle that ``column`` was fixed after an exposure column (the rule
    every stage reads an order with, ``settled_order``)."""
    return any(settled_order(records, e, column) is not None for e in exposure)


def _order_problem(subject: Entry) -> str | None:
    late = sorted(
        {
            c
            for r in subject.answer.rivals
            if r.kind == RivalKind.confounder
            for c in r.columns
            if after_exposure(subject.records, subject.exposure, c)
        }
    )
    if not late:
        return None
    return (
        f"{subject.answer.hypothesis_id}: {', '.join(late)} is fixed after the exposure, so it is "
        "not a cause of the exposure"
    )


ANSWER_RULES = (
    ToolRule(
        "Give one entry for each hypothesis id of the task, and no other id.",
        _ids_problem,
        "Write exactly one entry for each hypothesis id the task lists.",
    ),
)
ENTRY_RULES = (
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
        "Every ground a rival cites is a finding or a lead of the snapshot.",
        _ground_problem,
        "Cite only finding or lead ids the snapshot lists.",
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
        "A confounder rival names no column the records place after the exposure: such a column "
        "cannot cause the exposure.",
        _order_problem,
        "Name that column as a mediator (a step on the way from the exposure to the outcome) or "
        "leave it out.",
    ),
    ToolRule(
        "A statement is one plain sentence and holds no number.",
        _statement_problem,
        "Write the statement as a sentence without any digit.",
    ),
)

_PROSE = f"""\
You name the explanations that compete with each hypothesis of the task: what else would produce
the same pattern in the table. Code checks every rival, decides whether the table can tell it
from the hypothesis and never says which one is right; you do not judge that either. The task
gives each hypothesis (its id, statement, exposure and outcome columns, prediction and the
surprise code found in it, if any), the columns of the dictionary and the stored cards.

The kinds: {"; ".join(f"{k}: {w}" for k, w in RIVAL_WORDS.items())}.
A confounder, a direct effect, a mediator or a selection names the columns that measure it; a
reverse order names the exposure and outcome columns; a measurement error names a second column
that measures the same concept when one exists. Cite a card when a study names the explanation;
each card lists what it found (found), lines whose quote code has found in its abstract.
Each hypothesis lists third_columns: every column of the dictionary that is not its exposure, its
outcome or a key, and fixed_after_exposure: the third columns the records place after the
exposure. columns gives each one's meaning and its order: when it was fixed relative to
the exposure and how far that is settled, or "no order known". Name a third column in a rival
only when you can say from what it means how it would produce the pattern; you need not name
any, and no column is owed a judgment. A column the exposure could set is a mediator, and a
column that decides who is in the table, or that the exposure and the outcome both set, is a
selection; neither is a cause of both, so never file one as a confounder because it moves with
both.
Give every rival a prediction: what the table would show if the rival were true and the
hypothesis were not (the sign or size of the exposure's slope before and after the rival's column
is held fixed, or within its bands), so a later test can tell them apart. A mechanism that would
mask, inflate or reverse the relation is worth naming even when a column measures it only in
part. A reverse path (the outcome shaping the exposure) names how it would show: what the earlier
measure of the outcome predicts.
Answer by calling finish with entries."""

SYSTEM = f"{describe(_PROSE, (*ANSWER_RULES, *ENTRY_RULES))}\n\n{RULE}"


def answer_problems(answer: RivalsAnswer, ids: list[str]) -> list[str]:
    """Every rule the whole answer breaks, in the words the model reads."""
    return [p for rule in ANSWER_RULES if (p := rule.check(Answer(answer, tuple(ids))))]


def entry_problems(
    entry: EntryAnswer,
    columns: set[str],
    cards: set[str],
    records: Sequence[Decision],
    exposure: Sequence[str],
    grounds: Collection[str] | None = None,
) -> list[str]:
    """Every rule one entry breaks, in the words the model reads. ``records`` are the decision
    records held now and ``exposure`` the exposure columns of the entry's hypothesis; ``grounds``
    are the ids a rival may cite besides cards, and None leaves them unchecked."""
    subject = Entry(
        entry,
        frozenset(columns),
        frozenset(cards),
        tuple(records),
        tuple(exposure),
        None if grounds is None else frozenset(grounds),
    )
    return [p for rule in ENTRY_RULES if (p := rule.check(subject))]


def third_columns(h: dict[str, Any], dictionary: dict[str, dict[str, Any]]) -> list[str]:
    """Every column that can stand as a third variable of ``h`` (``adjustable``): not its exposure,
    its outcome or a key. The order of a column does not decide whether it is offered; it is
    shown beside the column, as proposed, confirmed or not known."""
    return [c for c in dictionary if adjustable(c, h, dictionary)]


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
        if others:
            # the time order of the outcome says nothing of a rival that names other columns: it
            # is settled by where those columns stand relative to the exposure
            named = ", ".join(others)
            if all(timeline.precedes(c, e) for c in others for e in exposure):
                return True, (
                    f"{named} is confirmed before the exposure, so adjusting for it tells it apart"
                )
            if all(timeline.precedes(e, c) for c in others for e in exposure):
                return False, (
                    f"{named} is confirmed after the exposure, so it cannot have led to it; "
                    "the table holds no column of the earlier state"
                )
            return False, f"the time order of {named} to the exposure is not confirmed"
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


def with_brief_cards(
    found: list[dict[str, Any]], third_cards: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """``found`` where each confounder rival also cites the cards that the brief of the cell names
    for a third variable measured by one of its columns (``third_cards``, by column). A card the
    model already cited stays; no other kind of rival changes."""
    confounder = RivalKind.confounder.value

    def cited(r: dict[str, Any]) -> list[str]:
        named = (c for column in r.get("columns") or [] for c in third_cards.get(column, []))
        return list(dict.fromkeys([*(r.get("card_ids") or []), *named]))

    return [{**r, "card_ids": cited(r)} if r["kind"] == confounder else r for r in found]


def as_records_stand(
    record: dict[str, Any] | None, h: dict[str, Any], records: Sequence[Decision]
) -> dict[str, Any] | None:
    """``record`` (the rivals of ``h``) as the decision records in force now stand: a reverse
    order the records settle on a ground a reader can see (``settled_order``) is told apart, with
    that ground in its note, and the cause no column measures is named by the causes the records
    hold. The rivals were told apart when they were written; a record written later (the
    researcher's own words) would otherwise leave them saying what no record says any more."""
    if not record:
        return record
    exposure, outcome = h["variables"]["exposure"], h["variables"]["outcome"]
    own = {*exposure, *outcome}
    pairs = [(e, o) for e in exposure for o in outcome]
    settled = {pair: settled_order(records, *pair) for pair in pairs}
    named = list(
        dict.fromkeys(str(c.value) for pair in pairs for c in unmeasured_causes(records, *pair))
    )
    found = []
    for rival in record["rivals"]:
        if (
            rival["kind"] == RivalKind.reverse_order.value
            and not rival["distinguishable"]
            # the order of the outcome settles only a rival of the hypothesis's own columns
            and set(rival.get("columns") or []) <= own
            and pairs
            and all(settled.values())
        ):
            grounds = "; ".join(
                f"{r.subject} came after the exposure: {ground_words(r)}"
                for r in {r.id: r for r in settled.values() if r is not None}.values()
            )
            rival = {
                **rival,
                "distinguishable": True,
                "distinguishing_note": f"the order is settled: {grounds}",
            }
        elif named and unmeasured(rival.get("columns") or [], rival.get("card_ids") or []):
            rival = {
                **rival,
                "statement": f"A cause of both that no column of the table measures, such as "
                f"{', '.join(named)}, may produce the relation.",
            }
        found.append(rival)
    return {**record, "rivals": found}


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


#: The longest rival statement a line shows, in characters; a longer one is not cut: the line
#: keeps the kind's words with the rival's place among those of its kind.
OWN_WORDS_MAX = 140


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


def _place(n: int) -> str:
    return f"the {_ORDINALS[n - 1]} one" if n <= len(_ORDINALS) else f"number {n}"


def _own_words(rival: dict[str, Any]) -> str:
    """The rival's own statement, without its final stop, when it is short enough for a line."""
    said = " ".join(str(rival.get("statement") or "").split()).rstrip(".")
    return said if said and len(said) <= OWN_WORDS_MAX else ""


def line(record: dict[str, Any] | None) -> str:
    """The rivals of one hypothesis in a few words for the selection question; empty without a
    record."""
    if not record:
        return ""
    parts = []
    kinds = Counter(rival["kind"] for rival in record["rivals"])
    seen: Counter[str] = Counter()
    for rival in record["rivals"]:
        named = ", ".join(rival.get("columns") or []) or "no column of the table"
        if not rival["distinguishable"]:
            told = "it cannot"
        elif rival["kind"] in ADJUSTED and (
            not rival.get("scan_id") or UNREAD in rival.get("distinguishing_note", "")
        ):
            told = "the table could tell it apart, not checked on it yet"
        else:
            told = "the table can tell it apart"
        words = RIVAL_WORDS.get(rival["kind"], rival["kind"].replace("_", " "))
        if kinds[rival["kind"]] > 1:
            # two rivals of one kind read the same in the kind's words: each says its own
            seen[rival["kind"]] += 1
            words = _own_words(rival) or f"{words}, {_place(seen[rival['kind']])}"
        parts.append(f"{words} ({named}; {told})")
    text = f" Rivals: {'; '.join(parts)}."
    if record.get("surprise"):
        text += f" Surprise: {'; '.join(record['surprise'])}."
    return text
