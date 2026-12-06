"""What a researcher states in their own words, at any question of any stage, read into the
decision records it settles; a statement becomes the researcher's only when they confirm it.

The one path, in three parts:

1. ``read``: one model call reads the words into candidate statements of the kinds a ``Frame``
   allows: when a column was fixed relative to the exposure (``column_time``), what a column is
   to the pair (``covariate_role``), a cause of both that no column measures
   (``unmeasured_cause``), the smallest difference that matters (``margin``) and that the
   exposure was assigned at random (``assignment``), and that the researcher has already seen
   data or results of the file (``prior_look``). Each candidate
   carries the words of the reply that say it. Code keeps a candidate only when that quote is the
   researcher's own text, its subject is one the frame names and its value one the kind allows.
   What it cannot place is kept as a part to ask about, never guessed; an ask for a change of the
   work is kept as a request for the stage's agent.
2. ``confirm``: one question shows each candidate in one line ("I understood: ...") and each part
   that was not placed. Only the researcher's own yes confirms; any other answer, or an answer the
   researcher did not give (an auto run), confirms nothing.
3. ``record``: each confirmed statement is written through the stage's own writer as a record of
   the researcher, with their quote as its reason and the question as its evidence.

``take`` runs the three. ``named`` finds the records the words name by their id (an objection to
one record of a plan), by code alone. The stage's agent then acts on the records with the stage's
own tools; the words themselves still reach it as the refusal of the call they answered."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from logos_contract.handoff_decisions import (
    ASSIGNMENT,
    COLUMN_TIME,
    COVARIATE_ROLE,
    MARGIN,
    PRIOR_LOOK,
    PRIOR_LOOK_SUBJECT,
    UNMEASURED_CAUSE,
    Decision,
    ground_words,
    in_force,
    role_subject,
)
from logos_contract.words import TIER_WORDS
from pydantic import BaseModel

from logos_engine import researcher_additions as additions
from logos_engine.agent import Finish, run_call_blocking
from logos_engine.context import Answer, AskOption
from logos_engine.decisions import DecisionRefused, note, of_workspace, value_words
from logos_engine.harness import Ask, Question, QuestionRefused, Workspace, ask_question, owed
from logos_engine.harness import frame as framed
from logos_engine.harness import requests as asked
from logos_engine.i18n import add_templates, add_words
from logos_engine.quotes import quoted_once

logger = logging.getLogger("logos_engine.statements")

__all__ = [
    "KINDS",
    "against",
    "declarations_frame",
    "Frame",
    "Reading",
    "Statement",
    "confirm",
    "named",
    "parts",
    "read",
    "record",
    "take",
]

#: The kinds of record a researcher's words may settle.
KINDS = (COLUMN_TIME, COVARIATE_ROLE, UNMEASURED_CAUSE, MARGIN, ASSIGNMENT, PRIOR_LOOK)
#: The line of a statement that the researcher has already seen data or results of the file.
PRIOR_LOOK_LINE = "you have already seen data or results of this file before the plan"
#: The orders a statement gives a column, relative to the exposure.
ORDERS = ("before", "after")
#: How a line says the order of a column (``{column} {when} {exposure}``).
FIXED_BEFORE = "was fixed before"
CAME_AFTER = "came after"

#: The sentences of the question that confirms what the researcher said, in the order it shows them.
UNDERSTOOD = "I understood:"
CHECK_FIRST = (
    "Check these first: recording them replaces what the run holds now, or rests on your word "
    "alone."
)
UNPLACED = (
    "I could not place these words on a column or a decision; type them again with the column "
    "they are about, or leave them:"
)
AS_REQUEST = "Passed to the agent as your request, as you typed it:"
WROTE = "(you wrote: "
DIFFERS = "this differs from what the run has now"
STAYS_OPEN = "stays open"
RECORD_THESE = "Record these lines as your decisions?"
UNPLACED_ASK = "Some of your words could not be placed. Say them again?"
NOTHING_RECORDED = "Nothing from your words is recorded. Leave it so?"
CHOOSE_RECORD = 'Choose "Record these as mine" if every line says what you meant.'
TYPE_AGAIN = "Type the words again with the column they are about."
NOT_MEANT_NOTE = (
    'Choose "Not what I meant" and nothing is recorded; your words still reach the agent as '
    "you typed them. Or type the lines again in other words."
)
YOURS = "A decision you state is yours: later steps act on it and do not ask it again."
ONLY_YOU = "Only you can say whether these lines are what you meant."
NOT_MEANT_OPTION = ("Not what I meant", "Leave them")
NOT_MEANT_WHAT = "Nothing is recorded; the agent reads your words as you typed them."
RECORD_OPTION = (
    "Record these as mine",
    "Each line is recorded as your decision, with your words beside it.",
)
AGAIN_OPTION = ("I will type them again", "Type the words with the column they are about.")
#: The roles a statement gives a third column; ``cannot_tell`` is no statement.
ROLES = ("common_cause", "mediator", "collider", "not_a_cause")
#: The options of the question that confirms; the one that records nothing comes first.
NOT_MEANT, RECORD = "not_meant", "record"
HEADER = "Your words"
#: How many times typed words at the confirming question are read again.
ROUNDS = 2

_ROLE_WORDS = {
    "common_cause": "a common cause of {e} and {o}: it changes both, and neither changes it",
    "mediator": "a step between {e} and {o}: {e} changes it, and it changes {o}",
    "collider": "changed by both {e} and {o}",
    "not_a_cause": "neither a cause of {e} nor of {o}",
}


@dataclass(frozen=True)
class Frame:
    """What the words may speak of at this question: the stage that records, the columns of the
    table (name to meaning), the exposure and outcome pairs and the hypotheses (id to pair, for a
    margin). ``upstream`` gives the records the stage was built on, for a stage that holds none of
    its own yet (``decisions.of_workspace``). ``kinds`` limits what is read."""

    stage: str
    columns: Mapping[str, str]
    pairs: Sequence[tuple[str, str]]
    hypotheses: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    kinds: tuple[str, ...] = KINDS
    upstream: Callable[[Workspace], Sequence[Any]] = lambda ws: ()
    #: For a column placed before the exposure: what the table's own records say against being
    #: able to know it (one cross-section, the exposure's questionnaire, a concurrent timeline).
    facts: Callable[[str], Sequence[str]] = lambda column: ()
    #: Called with the context, the workspace and the statements just recorded, so the stage can
    #: build again whatever it derived from the records they replace.
    recorded: Callable[[Any, Workspace, Sequence[Any]], None] | None = None
    #: Called with the workspace and each unit of the words code could not place; gives back what
    #: the stage did not take from it (a stage reads on its own what the words say of the study,
    #: such as what the analysis is for), so a taken part is no longer listed as not placed.
    took: Callable[[Workspace, str], str] | None = None


def declarations_frame(
    stage: str, upstream: Callable[[Workspace], Sequence[Any]] = lambda ws: ()
) -> Frame:
    """The frame of a stage that holds no column or hypothesis to speak of yet (or none to read
    words against): the researcher's words are read only for what they say they have already
    seen (``prior_look``), which needs neither. Words of any other kind are left to the stage's
    agent as they were typed and are not asked about."""
    return Frame(stage=stage, columns={}, pairs=[], kinds=(PRIOR_LOOK,), upstream=upstream)


@dataclass(frozen=True)
class Statement:
    """One candidate decision: the record it would write and the line the researcher reads."""

    kind: str
    subject: str
    value: Any
    quote: str
    line: str


@dataclass(frozen=True)
class Reading:
    statements: tuple[Statement, ...] = ()
    #: Parts of the words code could not place, in the researcher's words.
    unplaced: tuple[str, ...] = ()
    #: Asks for a change of the work, in the researcher's words: the agent's to act on.
    requests: tuple[str, ...] = ()
    #: Candidates the model gave whose quote is not the researcher's text: never shown.
    dropped: int = 0
    #: For a statement that differs from the record in force: that record and its ground, shown
    #: beside the line so the researcher sees what their words would replace.
    differs: tuple[str, ...] = ()
    #: Columns the researcher says they cannot place, each with their words: shown, never
    #: recorded, and no part to ask about.
    open: tuple[tuple[str, str], ...] = ()
    #: The words of the researcher this reading is of, as they typed them.
    said: str = ""

    def __bool__(self) -> bool:
        return bool(self.statements or self.unplaced or self.open or self.requests)


READ_SYSTEM = """You read what a researcher typed in answer to a question about their study. \
Split the words into items; quote whole sentences or numbered parts. Each item is one of:
- order: the words say when a column was fixed relative to the exposure: before it (fixed or \
recorded before the exposure happened) or after it (the exposure could have changed it, or it \
was recorded later). That the outcome came after the exposure is an order item on the outcome \
column with the value after.
- role: the words say what a third column is to an exposure and an outcome: common_cause (it \
affects both and neither affects it), mediator, collider or not_a_cause.
- unmeasured_cause: the words name a cause of both the exposure and the outcome that no column \
of the table measures; the value is its name in a few words, one item per cause.
- margin: the words state the smallest difference in the outcome that matters, as one number.
- assignment: the words say that who got the exposure was decided at random (a lottery, a random \
draw, a coin flip, randomised); the hypothesis is the id it is about. Words that say people or \
staff chose, or that say nothing of how it was assigned, are no assignment item.
- prior_look: the words say the researcher has already seen data or results of this file: an \
earlier run or analysis on it (also one named only by an id) and what it found or showed, a \
table, a chart or an average of its rows. Quote the words that say what was seen. \
Words that say they have seen nothing of it are no prior_look item. Words about a finding of \
this study's own run that the run showed them on its exploration rows (a finding they chose to \
confirm, an estimate of the exploration step) are no prior_look item: the run shows these by \
design, before the confirmation rows are touched. Words that restate or read a result this \
study's own run showed them after its lock (the estimate, interval or verdict of a claim they are \
asked to accept) are no prior_look item either: the run unsealed it for them.
- open: the words say the researcher cannot say when a column was fixed relative to the exposure \
(unknown, I do not know, cannot say, not sure); the column is the one named. It is no order and \
no unclear item.
- request: the words ask for a change of the work: adjust for or drop a column, test or state \
something plainly, add a hypothesis or a rival explanation, search for or show studies, or \
state the question differently ("add a rival H2: weaker students select into tutoring" is a \
request).
- unclear: the words state something of the study you cannot put in one of the kinds above.
An item is a statement only when the words assert it as a fact of this study. Words that only \
suppose it (if, may, might, could, would), guess it (I think, probably, maybe, I guess) or ask \
it are one unclear item with those words as its quote, never an order, role, cause or margin. \
The quote alone, read without the rest of the reply, must say the item: a column named only as \
a group to compare within states no order and no role, and an outcome named alone states no \
order. An order needs words of time in its quote (before, after, during, following, a date, a \
month, a year, or the words for these in the language typed); a comparison between groups states \
no order. The words the question itself offers count as words of time, in any language: a column \
named with before, after or changed (the exposure changed it) states its order, so "G1 changed" \
is an order item on G1 with the value after, and "G3 sau paid" is an order item on G3 with the \
value after. A role needs words that say the \
column changes the exposure and the outcome, each.
Use only the column names and hypothesis ids listed. Copy into quote the words of the reply that \
say the item, exactly as typed, in the language typed. Never add an item the words do not state; \
one sentence may give several items, each with its own quote. Leave out greetings and opinions \
that state nothing."""


class _Item(BaseModel):
    kind: Literal[
        "order",
        "role",
        "unmeasured_cause",
        "margin",
        "assignment",
        "prior_look",
        "open",
        "request",
        "unclear",
    ]
    column: str = ""
    exposure: str = ""
    outcome: str = ""
    value: str = ""
    hypothesis: str = ""
    quote: str


class _Read(BaseModel):
    items: list[_Item]


_KIND_OF_ITEM = {
    "order": COLUMN_TIME,
    "role": COVARIATE_ROLE,
    "unmeasured_cause": UNMEASURED_CAUSE,
    "margin": MARGIN,
    "assignment": ASSIGNMENT,
    "prior_look": PRIOR_LOOK,
}


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def _pair(frame: Frame, item: _Item) -> tuple[str, str] | None:
    if item.exposure or item.outcome:
        found = (item.exposure, item.outcome)
        return found if found in frame.pairs else None
    return frame.pairs[0] if len(set(frame.pairs)) == 1 else None


def _placed(frame: Frame, item: _Item) -> Statement | None:
    """The statement ``item`` gives, or None when code cannot place it on a record of the frame."""
    kind = _KIND_OF_ITEM.get(item.kind)
    if kind is None or kind not in frame.kinds:
        return None
    quote, value = " ".join(item.quote.split()), item.value.strip()
    if kind == COLUMN_TIME:
        # an order is relative to the exposure alone: the item's, or the one every pair shares
        exposures = list(dict.fromkeys(e for e, _ in frame.pairs))
        exposure = item.exposure if item.exposure in exposures else None
        if exposure is None and not item.exposure and len(exposures) == 1:
            exposure = exposures[0]
        if item.column not in frame.columns or value not in ORDERS or exposure is None:
            return None
        if item.column == exposure:
            return None
        when = FIXED_BEFORE if value == "before" else CAME_AFTER
        return Statement(kind, item.column, value, quote, f"{item.column} {when} {exposure}")
    if kind == COVARIATE_ROLE:
        pair = _pair(frame, item)
        if pair is None or item.column not in frame.columns or item.column in pair:
            return None
        if value not in ROLES:
            return None
        line = f"{item.column} is " + _ROLE_WORDS[value].format(e=pair[0], o=pair[1])
        return Statement(kind, role_subject(*pair, item.column), value, quote, line)
    if kind == UNMEASURED_CAUSE:
        pair = _pair(frame, item)
        name = " ".join(value.split())
        if pair is None or not name or name in frame.columns:
            return None
        line = f"{name} changes both {pair[0]} and {pair[1]}, and no column measures it"
        return Statement(kind, role_subject(*pair, name.casefold()), name, quote, line)
    if kind == PRIOR_LOOK:
        return Statement(kind, PRIOR_LOOK_SUBJECT, "seen", quote, PRIOR_LOOK_LINE)
    if item.hypothesis not in frame.hypotheses:
        return None
    if kind == ASSIGNMENT:
        exposure = frame.hypotheses[item.hypothesis][0]
        line = f"who got {exposure} was decided at random, for {item.hypothesis}"
        return Statement(kind, item.hypothesis, "random", quote, line)
    # a margin: a positive number on a hypothesis the frame names
    try:
        size = float(value)
    except ValueError:
        return None
    if not size > 0:
        return None
    outcome = frame.hypotheses[item.hypothesis][1]
    line = f"the smallest difference in {outcome} that matters for {item.hypothesis} is {value}"
    return Statement(kind, item.hypothesis, size, quote, line)


def read(ctx: Any, text: str, frame: Frame) -> Reading:
    """The statements ``text`` gives on the records of ``frame``, read by one model call and
    checked by code. A call that fails reads nothing, and the words stay a request."""
    words = text.strip()
    if not words:
        return Reading()
    task = json.dumps(
        {
            "columns": dict(frame.columns),
            "pairs": [{"exposure": e, "outcome": o} for e, o in frame.pairs],
            "hypotheses": {
                h: {"exposure": e, "outcome": o} for h, (e, o) in frame.hypotheses.items()
            },
            "reply": words,
        },
        ensure_ascii=False,
    )
    try:
        result = run_call_blocking(
            ctx,
            "statements",
            role="review",
            system=READ_SYSTEM,
            task=task,
            finish=Finish(_Read, lambda answer, trace: []),
            repairs=1,
        )
    except Exception:  # noqa: BLE001 - words nobody could read stay the researcher's request
        logger.warning("the researcher's words could not be read", exc_info=True)
        return Reading(requests=(words,), said=words)
    return _checked(result.output.items if result.output else [], words, frame)


#: A numbered part that starts after whitespace or at the start: ``(1)``, ``(a)``.
_PART = re.compile(r"(?:(?<=\s)|^)\((?:\d{1,2}|[A-Za-z])\)", re.MULTILINE)
#: A numbered part that starts a line: ``1.``, ``1)``, ``a)``.
_LINE_PART = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[A-Za-z]\))(?=\s)", re.MULTILINE)
#: The end of a sentence: ``.``, ``?`` or ``!`` followed by whitespace or the end (so not ``0.5``).
_SENTENCE_END = re.compile(r"[.?!…]+[\"')\]”’]*(?=\s|$)")
_MARKER_ONLY = re.compile(r"^\W*(?:\d{1,2}|[A-Za-z])?\W*$")


def units(text: str) -> list[tuple[int, int]]:
    """The spans of ``text`` that are one unit each, by code alone: a numbered part, a line, or
    otherwise a sentence. A span is the unit's words as typed, without the whitespace around it."""
    cuts = {0, len(text)}
    parts = [m.start() for m in _PART.finditer(text)]
    parts += [m.start() for m in _LINE_PART.finditer(text)]
    cuts.update(parts)
    cuts.update(m.end() for m in re.finditer(r"\n", text))
    if "\n" not in text.strip():
        # sentences cut a text only where no numbered part or line break already does
        stop = min(parts, default=len(text))
        cuts.update(m.end() for m in _SENTENCE_END.finditer(text) if m.end() <= stop)
    edges = sorted(cuts)
    spans: list[tuple[int, int]] = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        piece = text[lo:hi]
        if not piece.strip():
            continue
        lo += len(piece) - len(piece.lstrip())
        hi -= len(piece) - len(piece.rstrip())
        spans.append((lo, hi))
    merged: list[tuple[int, int]] = []
    carry: int | None = None
    for lo, hi in spans:
        # a marker alone ("1." before its sentence) belongs to the unit after it
        if _MARKER_ONLY.match(text[lo:hi]) and (lo, hi) != spans[-1]:
            carry = lo if carry is None else carry
            continue
        merged.append((lo if carry is None else carry, hi))
        carry = None
    if carry is not None:
        merged.append((carry, spans[-1][1]))
    return merged


def parts(text: str) -> list[str]:
    """The units of ``text`` (``units``) as typed, one string each, spaces collapsed. Words that
    come before the first numbered part are not a unit of their own: they open that part."""
    spans = units(text)
    found = [" ".join(text[lo:hi].split()) for lo, hi in spans]
    first = next(
        (
            n
            for n, (lo, hi) in enumerate(spans)
            if _PART.match(text[lo:hi]) or _LINE_PART.match(text[lo:hi])
        ),
        0,
    )
    return [" ".join(found[: first + 1]), *found[first + 1 :]] if found else []


def _touched(text: str, quote: str, spans: Sequence[tuple[int, int]]) -> set[int]:
    """The indexes of the units of ``text`` that ``quote`` touches; empty when it is not found."""
    chars: list[str] = []
    where: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                where.append(i)
            continue
        for c in ch.casefold():
            chars.append(c)
            where.append(i)
    at = "".join(chars).find(_plain(quote))
    if at < 0 or not quote.strip():
        return set()
    first, last = where[at], where[at + len(_plain(quote)) - 1]
    return {n for n, (lo, hi) in enumerate(spans) if lo <= last and hi > first}


def _checked(items: Sequence[_Item], text: str, frame: Frame) -> Reading:
    """The reading of ``items``: a candidate stands only on the researcher's own words, once per
    record; the rest is a part to ask about or a request. A request is one whole unit of the
    words (``units``), however many quotes the model gave in it; a unit no quote touches is a
    part to ask about, whole."""
    own = _plain(text)
    spans = units(text)
    statements: dict[tuple[str, str], Statement] = {}
    unplaced: list[str] = []
    asked_units: set[int] = set()
    touched: set[int] = set()
    loose: list[str] = []
    open_: dict[str, str] = {}
    dropped = 0
    for item in items:
        quote = " ".join(item.quote.split())
        if not quote or _plain(quote) not in own:
            dropped += 1
            continue
        hit = _touched(text, quote, spans)
        touched |= hit
        if item.kind == "request":
            if hit:
                asked_units |= hit
            else:
                loose.append(quote)
            continue
        if item.kind == "open":
            if item.column in frame.columns and COLUMN_TIME in frame.kinds:
                open_.setdefault(item.column, quote)
            else:
                unplaced.append(quote)
            continue
        found = _placed(frame, item)
        if found is None:
            unplaced.append(quote)
            continue
        key = (found.kind, found.subject)
        if key in statements and statements[key].value != found.value:
            # two values for one record: the researcher is asked, nothing is picked
            unplaced += [statements.pop(key).quote, quote]
            continue
        statements.setdefault(key, found)
    placed = {s.quote for s in statements.values()}
    requests = [" ".join(text[spans[n][0] : spans[n][1]].split()) for n in sorted(asked_units)]
    kept: list[str] = []
    for quote in unplaced:
        if quote in placed:
            continue
        hit = _touched(text, quote, spans)
        kept += [" ".join(text[spans[n][0] : spans[n][1]].split()) for n in sorted(hit)] or [quote]
    for n, (lo, hi) in enumerate(spans):
        whole = " ".join(text[lo:hi].split())
        if n not in touched and any(c.isalnum() for c in whole):
            kept.append(whole)
    return Reading(
        statements=tuple(statements.values()),
        unplaced=tuple(dict.fromkeys(kept)),
        requests=tuple(dict.fromkeys(requests + loose)),
        dropped=dropped,
        open=tuple((c, q) for c, q in open_.items() if (COLUMN_TIME, c) not in statements),
        said=text,
    )


def against(reading: Reading, records: Sequence[Decision], frame: Frame | None = None) -> Reading:
    """``reading`` with a line for each statement that differs from the record in force on its
    subject: what that record holds and on what ground (a document, the agent, code). A column
    placed before the exposure that the table's own records give no ground for (``frame.facts``)
    gets a line too: a challenge, never a block, since the order is the researcher's to state."""
    differs = []
    for s in reading.statements:
        if frame is not None and s.kind == COLUMN_TIME and s.value == "before":
            if seen := frame.facts(s.subject):
                differs.append(
                    f"{s.line}: {'; '.join(seen)}. The table cannot show which came first, so "
                    "'before' rests on your word, and the plan states it as a limit"
                )
        held = in_force(records, s.kind, s.subject)
        if held is None or held.value == s.value or held.by == "researcher":
            continue
        differs.append(
            f"{s.line}: {DIFFERS} ({value_words(held.value, held.kind)}); {ground_words(held)}"
        )
    return replace(reading, differs=tuple(differs))


def question_words(reading: Reading) -> str:
    """The question that confirms ``reading``: each statement in one line, then the parts code
    could not place and what goes to the agent as it was typed."""
    lines = []
    if reading.statements:
        lines.append(UNDERSTOOD)
        lines += [f'- {s.line} {WROTE}"{s.quote}")' for s in reading.statements]
    if reading.differs:
        lines.append(CHECK_FIRST)
        lines += [f"- {d}" for d in reading.differs]
    lines += [f'- {c} {STAYS_OPEN} {WROTE}"{q}")' for c, q in reading.open]
    if reading.unplaced:
        lines.append(UNPLACED)
        lines += [f'- "{q}"' for q in reading.unplaced]
    if reading.requests:
        lines.append(AS_REQUEST)
        lines += [f'- "{q}"' for q in reading.requests]
    if reading.statements:
        decision = RECORD_THESE
    elif reading.unplaced:
        decision = UNPLACED_ASK
    else:
        decision = NOTHING_RECORDED
    return framed(
        decision,
        quoted_once("\n".join(lines)),
        CHOOSE_RECORD if reading.statements else TYPE_AGAIN,
        NOT_MEANT_NOTE,
        YOURS,
    )


def _options(reading: Reading) -> tuple[AskOption, ...]:
    found = [
        AskOption(
            id=NOT_MEANT,
            label=NOT_MEANT_OPTION[0] if reading.statements else NOT_MEANT_OPTION[1],
            description=NOT_MEANT_WHAT,
        )
    ]
    label, description = RECORD_OPTION if reading.statements else AGAIN_OPTION
    found.append(AskOption(id=RECORD, label=label, description=description))
    return tuple(found)


def _ask(ctx: Any, key: str, reading: Reading) -> Answer:
    ask = Ask(
        header=HEADER,
        text=question_words(reading),
        options=_options(reading),
        recommended=NOT_MEANT,
        why=ONLY_YOU,
        # an auto run applies the recommendation, which records nothing
        sealed=True,
    )
    return ask_question(ctx, Question(key, lambda _: ask, lambda ws, answer: None))


def _merged(held: Reading, new: Reading) -> Reading:
    """What the researcher has said so far: each statement of ``held`` stays unless ``new`` gives
    a value for the same record; the parts not placed are those of ``new`` alone."""
    kept = {(s.kind, s.subject): s for s in held.statements}
    kept.update({(s.kind, s.subject): s for s in new.statements})
    left = dict(held.open) | dict(new.open)
    return Reading(
        statements=tuple(kept.values()),
        unplaced=new.unplaced,
        requests=tuple(dict.fromkeys([*held.requests, *new.requests])),
        dropped=held.dropped + new.dropped,
        open=tuple((c, q) for c, q in left.items() if (COLUMN_TIME, c) not in kept),
        said="\n".join(x for x in (held.said, new.said) if x),
    )


def confirm(
    ctx: Any,
    key: str,
    reading: Reading,
    frame: Frame,
    records: Sequence[Decision] = (),
) -> tuple[tuple[Statement, ...], Reading]:
    """The statements the researcher confirmed, asked at the question ``key``, and the reading
    last shown to them. Words they type there are read again, at most ``ROUNDS`` times, and each
    reading joins what they said before (a newer value replaces an older one); the last typed
    words are always followed by one question on all of it, so nothing they said is dropped
    unasked. ``records`` are the records in force, for the lines that say what a statement would
    replace. A question the frame refuses confirms nothing."""
    shown = against(reading, records, frame)
    if owed(ctx) and (shown.statements or shown.unplaced) and not shown.differs:
        # every statement carries a quote code found in the researcher's own text and replaces
        # no record: it is recorded with the quote, and no click confirms it; the words not
        # placed are kept whole in the ledger (``take``), not asked about
        return shown.statements, shown
    if not (shown.statements or shown.unplaced or shown.open):
        # only requests to the agent: nothing was read that the researcher could confirm, so no
        # question is put whose only answer is to leave it
        return (), shown
    for round_ in range(ROUNDS + 1):
        if not shown:
            return (), shown
        try:
            answer = _ask(ctx, f"{key}#{round_ + 1}", shown)
        except QuestionRefused:
            logger.warning("the question that confirms a statement was refused")
            return (), shown
        if answer.by != "researcher":
            return (), shown
        if answer.option_id == RECORD and shown.statements:
            return shown.statements, shown
        typed = answer.text.strip()
        if not typed:
            return (), shown
        if round_ == ROUNDS:
            # no more reading: the words stay the agent's to act on, as typed
            return (), replace(shown, requests=(*shown.requests, typed))
        shown = against(_merged(shown, read(ctx, typed, frame)), records, frame)
    return (), shown


def record(
    ws: Workspace, statements: Sequence[Statement], frame: Frame, key: str, said: str
) -> tuple[list[str], list[str]]:
    """Write each confirmed statement as the researcher's record, confirmed, with their quote as
    the reason and the question that confirmed it as the evidence; ``said`` is their words, which
    the quote must be in. The lines written, and for each statement not written the line and why
    (a record they may not make, or one that may not overrule the record in force)."""
    written, refused = [], []
    for s in statements:
        try:
            made = note(
                ws,
                frame.upstream(ws),
                stage=frame.stage,
                kind=s.kind,
                subject=s.subject,
                value=s.value,
                by="researcher",
                reason=s.quote,
                evidence_refs=[f"said:{key}"],
                answer_ref=f"quote:{key}",
                said=said,
                quote=s.quote,
            )
        except DecisionRefused as exc:
            logger.info("a confirmed statement was not written: %s", exc)
            refused.append(f"{s.line}: {exc}")
            continue
        if made.by == "researcher":
            written.append(s.line)
        else:
            refused.append(f"{s.line}: {made.reason}")
    return written, refused


def _left(ws: Workspace, frame: Frame, reading: Reading) -> Reading:
    """``reading`` without what the stage took from the words not placed (``Frame.took``): a unit
    it took whole is gone, one it took a part of keeps the rest."""
    if frame.took is None or not reading.unplaced:
        return reading
    rest = (frame.took(ws, unit).strip() for unit in reading.unplaced)
    return replace(reading, unplaced=tuple(dict.fromkeys(u for u in rest if u)))


def take(ctx: Any, ws: Workspace, text: str, frame: Frame, key: str) -> dict[str, Any]:
    """Read ``text``, ask the researcher to confirm what was read, and record what they confirm.
    What it returns joins what the stage's agent reads: the lines recorded as the researcher's,
    the words not placed, the columns left open and the requests, as the last question showed
    them."""
    reading = _left(ws, frame, read(ctx, text, frame))
    if frame.kinds == (PRIOR_LOOK,):
        # a frame that reads one kind has no part to ask about for the rest
        reading = replace(reading, unplaced=(), requests=(), open=())
    confirmed, shown = confirm(
        ctx,
        key,
        reading,
        frame,
        of_workspace(ws, frame.upstream(ws)),
    )
    shown = _left(ws, frame, shown)
    written, refused = record(ws, confirmed, frame, key, shown.said) if confirmed else ([], [])
    if written and frame.recorded is not None:
        frame.recorded(ctx, ws, confirmed)
    told: dict[str, Any] = {}
    if written:
        told["recorded_as_researcher"] = written
    if refused:
        told["not_recorded_as_researcher"] = refused
    if shown.statements and not confirmed:
        told["not_confirmed"] = [s.line for s in shown.statements]
    if shown.unplaced:
        told["not_placed"] = list(shown.unplaced)
        for unit in additions.keep_unplaced(ws, shown.unplaced):
            ws.note_decided(f"{additions.UNPLACED_LINE}{unit}{additions.UNPLACED_TAIL}")
    if shown.open:
        told["left_open"] = [c for c, _ in shown.open]
    if shown.requests:
        # each is kept until the agent does it or declines it with a reason
        asked.add(ws, shown.requests, frame.stage)
        told["requests"] = list(shown.requests)
        told["open_requests"] = [{"id": r["id"], "quote": r["quote"]} for r in asked.open_of(ws)]
        told["next"] = (
            "close each open request with answer_request: done, recorded (citing one of its "
            "researcher_records), or declined with why"
        )
    return told


_ROLE_VI = {
    _ROLE_WORDS["common_cause"]: "là nguyên nhân chung của {e} và {o}: nó làm thay đổi cả hai, "
    "và không bên nào làm thay đổi nó",
    _ROLE_WORDS["mediator"]: "là bước trung gian giữa {e} và {o}: {e} làm thay đổi nó, và nó làm "
    "thay đổi {o}",
    _ROLE_WORDS["collider"]: "bị thay đổi bởi cả {e} và {o}",
    _ROLE_WORDS["not_a_cause"]: "không phải nguyên nhân của {e} cũng không phải của {o}",
}
_LINE_VI = {
    "{n} changes both {e} and {o}, and no column measures it": (
        "{n} làm thay đổi cả {e} và {o}, và không cột nào đo nó"
    ),
    "who got {e} was decided at random, for {hid}": (
        "ai nhận {e} được quyết định ngẫu nhiên, cho {hid}"
    ),
    "the smallest difference in {o} that matters for {hid} is {v}": (
        "chênh lệch nhỏ nhất của {o} còn có ý nghĩa cho {hid} là {v}"
    ),
}
_ORDER_VI = {FIXED_BEFORE: "có trước", CAME_AFTER: "đến sau"}
add_templates(
    "vi",
    [
        *(
            (f"{{c}} {when} {{e}} {WROTE}", f"{{c}} {said} {{e}} (bạn đã viết: ")
            for when, said in _ORDER_VI.items()
        ),
        *(
            (
                f"{{c}} {when} {{e}}: {DIFFERS} ({{held}}); {{ground}}",
                f"{{c}} {said} {{e}}: khác với điều lượt chạy đang giữ ({{held}}); {{ground}}",
            )
            for when, said in _ORDER_VI.items()
        ),
        (f"{{c}} {STAYS_OPEN} {WROTE}", "{c} vẫn để mở (bạn đã viết: "),
        *(
            (f"{{c}} is {english}{tail}", f"{{c}} {said}{shown_tail}")
            for english, said in _ROLE_VI.items()
            for tail, shown_tail in (
                (f" {WROTE}", " (bạn đã viết: "),
                (f": {DIFFERS} ({{held}}); {{ground}}",
                 ": khác với điều lượt chạy đang giữ ({held}); {ground}"),
            )
        ),
        *(
            (f"{english}{tail}", f"{said}{shown_tail}")
            for english, said in _LINE_VI.items()
            for tail, shown_tail in (
                (f" {WROTE}", " (bạn đã viết: "),
                (f": {DIFFERS} ({{held}}); {{ground}}",
                 ": khác với điều lượt chạy đang giữ ({held}); {ground}"),
            )
        ),
        # ``ground_words`` of the contract package writes these; it cannot reach the catalog
        ('you said so: "{reason}"', 'bạn đã nói vậy: "{reason}"'),
        ('a document of this run says "{sentence}"; an independent reading agrees',
         'một tài liệu của lượt chạy này nói "{sentence}"; một lần đọc độc lập đồng ý'),
        ("the assistant said so, based on: {reason}", "trợ lý nói vậy, dựa trên: {reason}"),
        ("an automatic check said so, based on: {reason}",
         "một phép kiểm tự động nói vậy, dựa trên: {reason}"),
        ("you said so", "bạn đã nói vậy"),
        ("the assistant said so", "trợ lý nói vậy"),
        ("an automatic check said so", "một phép kiểm tự động nói vậy"),
    ],
)  # fmt: skip
add_words(
    "vi",
    phrases={
        UNDERSTOOD: "Tôi hiểu như sau:",
        CHECK_FIRST: (
            "Hãy xem những dòng này trước: ghi lại chúng sẽ thay điều lượt chạy đang giữ, hoặc "
            "chỉ dựa trên lời bạn."
        ),
        UNPLACED: (
            "Tôi không gán được những lời này vào một cột hay một quyết định; hãy gõ lại kèm "
            "cột mà chúng nói tới, hoặc để nguyên:"
        ),
        AS_REQUEST: "Chuyển cho agent làm yêu cầu của bạn, đúng như bạn đã gõ:",
        WROTE: "(bạn đã viết: ",
        RECORD_THESE: "Ghi lại những dòng này thành các quyết định của bạn nhé?",
        UNPLACED_ASK: "Một số lời của bạn chưa gán được. Bạn nói lại nhé?",
        NOTHING_RECORDED: "Không có lời nào của bạn được ghi lại. Để như vậy nhé?",
        CHOOSE_RECORD: 'Chọn "Ghi nhận là lời của bạn" nếu mọi dòng đều đúng với ý bạn.',
        TYPE_AGAIN: "Hãy gõ lại những lời đó kèm cột mà chúng nói tới.",
        NOT_MEANT_NOTE: (
            'Chọn "Không đúng ý bạn" thì sẽ không ghi lại gì; tác nhân vẫn nhận được nguyên văn '
            "những gì bạn đã nhập. Hoặc nhập lại các dòng bằng cách diễn đạt khác."
        ),
        YOURS: (
            "Quyết định bạn nêu ra sẽ được xem là của bạn: các bước sau sẽ dựa vào đó và không "
            "hỏi lại."
        ),
        ONLY_YOU: "Chỉ bạn mới có thể xác nhận những dòng này có đúng với ý bạn không.",
        NOT_MEANT_OPTION[0]: "Không đúng ý bạn",
        NOT_MEANT_OPTION[1]: "Để nguyên",
        NOT_MEANT_WHAT: "Không ghi lại gì; tác nhân đọc nguyên văn những gì bạn đã nhập.",
        RECORD_OPTION[0]: "Ghi nhận là lời của bạn",
        RECORD_OPTION[1]: (
            "Mỗi dòng được ghi lại thành quyết định của bạn, kèm theo nguyên văn lời bạn đã viết."
        ),
        PRIOR_LOOK_LINE: "bạn đã xem dữ liệu hoặc kết quả của tệp này trước kế hoạch",
        AGAIN_OPTION[0]: "Tôi sẽ gõ lại",
        AGAIN_OPTION[1]: "Gõ những lời đó kèm cột mà chúng nói tới.",
        TIER_WORDS["before"]: "có trước yếu tố nghiên cứu",
        TIER_WORDS["concurrent"]: "cùng lúc với yếu tố nghiên cứu",
        TIER_WORDS["after"]: "có sau yếu tố nghiên cứu",
    },
)


def named(records: Sequence[Decision], text: str) -> dict[str, Decision]:
    """The records ``text`` names by their id, by code: an objection to a record of a plan."""
    return {
        r.id: r
        for r in records
        if r.status != "overruled" and re.search(rf"(?<![\w:#]){re.escape(r.id)}(?!\d)", text)
    }
