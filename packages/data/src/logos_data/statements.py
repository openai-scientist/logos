"""What is known of a study beside its rows, held once for the whole project: when a column was
measured and the size that matters. Every Workspace reads it here; a plan keeps the copy it was
made from.

Each statement says how it stands. What a person said stands above what a source shows, and that
above what an assistant took for granted, whichever was written last. A person who says it again
corrects themself. Where a person and a source differ, both are given.
Which columns hold personal data has its own one home (``datasets.personal_columns``)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

Aspect = Literal["timing", "size_that_matters"]
#: ``said``: a person's words; ``sourced``: a document shows it; ``assumed``: an assistant took it
#: so; ``not_known``: a person was asked and nobody knows. No statement: nobody asked
Status = Literal["said", "sourced", "assumed", "not_known"]
SETTLED = ("said", "sourced")
#: the subject of a size no outcome column was named for (an older study's)
STUDY = "study"

#: When a column was measured, on one line of time: before the groups were set; after them and
#: before the outcome; before the outcome, with nothing said of the groups; after the outcome
BEFORE_GROUPS, AFTER_GROUPS = "before_groups", "after_groups"
BEFORE_OUTCOME, AFTER_OUTCOME = "before_outcome", "after_outcome"
MOMENTS = (BEFORE_GROUPS, AFTER_GROUPS, BEFORE_OUTCOME, AFTER_OUTCOME)
Moment = Literal["before_groups", "after_groups", "before_outcome", "after_outcome"]
#: each moment as a reader is told it; None: they were asked and nobody knows
IN_WORDS = {
    BEFORE_GROUPS: "measured before the groups were set",
    AFTER_GROUPS: "measured after the groups were set and before the outcome",
    BEFORE_OUTCOME: "known before the outcome",
    AFTER_OUTCOME: "known only after the outcome",
    None: "nobody knows when it was measured",
}


@dataclass(frozen=True, slots=True)
class Statement:
    subject: str  # a column's name (the outcome's, for a size), or STUDY
    aspect: Aspect
    value: Any  # a moment, or {"amount", "unit"}; None when nobody knows
    status: Status
    words: str  # what was said, or what the source or the assistant says, uncut
    source: str  # the record or document it rests on
    by: str  # the person, the document or the assistant that says it
    id: str = ""  # the record that holds the statement


@dataclass(frozen=True, slots=True)
class Standing:
    """What stands on one subject and aspect. ``against``: what another person or a source says
    otherwise, shown beside it."""

    now: Statement
    against: tuple[Statement, ...] = ()


Known = Mapping[tuple[str, str], Standing]


#: what stands first; among equals, the last said
_ORDER = ("assumed", "not_known", "sourced", "said")


def standing(statements: Iterable[Statement]) -> dict[tuple[str, str], Standing]:
    """What stands, by subject and aspect, from the statements in the order they were made: of
    each speaker their own last word."""
    found: dict[tuple[str, str], dict[str, Statement]] = {}
    for one in statements:
        latest = found.setdefault((one.subject, one.aspect), {})
        latest.pop(one.by, None)
        latest[one.by] = one
    out = {}
    for key, latest in found.items():
        now = max(reversed(latest.values()), key=lambda s: _ORDER.index(s.status))
        out[key] = Standing(now, tuple(
            s for s in latest.values() if s.status in SETTLED and s.value != now.value
        ))  # fmt: skip
    return out


def known_of(record: Any) -> Known:
    """What is known of the study a core record belongs to: whoever loads the record gives it
    (``record.known``), for it is the whole project's and no record of one Workspace holds it."""
    return getattr(record, "known", None) or {}


def timing(known: Known) -> dict[str, Statement]:
    """When each column was measured, as it stands now."""
    return {subject: s.now for (subject, aspect), s in known.items() if aspect == "timing"}


def size(known: Known, outcomes: Iterable[str]) -> Statement | None:
    """The size that matters on one of ``outcomes``, as it stands now; None when nobody gave an
    amount."""
    held = [known[at].now for o in (*outcomes, STUDY) if (at := (o, "size_that_matters")) in known]
    given = [s for s in held if s.value]
    return next((s for s in given if s.status in SETTLED), given[0] if given else None)


def as_sesoi(made: Statement, unsaid: str) -> dict[str, Any]:
    """A size as the question stage writes it; ``unsaid``: its source when no words came with it."""
    held = made.value
    return {
        "value": held["amount"],
        "metric": held["unit"],
        "source": made.words or unsaid,
        **({"as_recorded": True} if held.get("as_recorded") else {}),
    }


def in_words(made: Statement) -> str:
    """What a statement says, without its subject."""
    if made.aspect == "timing":
        return IN_WORDS[made.value]
    held = made.value
    return "the size that matters is " + (
        f"{held['amount']:g} {held['unit']}" if held else "not known"
    )


#: why a data handoff forbids a column by its time
KNOWN_LATE = "known only after the outcome"
#: why it forbids a name as a predictor: it leaks nothing, and says which rows belong together
NAMES_A_UNIT = "names the case a row belongs to, measures nothing of it"


def lifted(rule: Mapping[str, Any], known: Mapping[str, Statement]) -> bool:
    """Whether a rule handed on against a column known too late no longer holds: somebody said
    since that it is known before the outcome."""
    value, columns = rule.get("value"), rule.get("columns") or [None]
    held = known.get(columns[0])
    return (
        isinstance(value, Mapping)
        and value.get("why") == KNOWN_LATE
        and held is not None
        and held.status in SETTLED
        and before_outcome(held.value) is True
    )


def before_outcome(moment: str | None) -> bool | None:
    """Whether a column measured then was known before the outcome; None when not said."""
    return None if moment not in MOMENTS else moment != AFTER_OUTCOME


def before_groups(moment: str | None) -> Literal["yes", "no", "unknown"]:
    """Whether a column measured then was there before the groups were set."""
    if moment == BEFORE_GROUPS:
        return "yes"
    return "no" if moment in (AFTER_GROUPS, AFTER_OUTCOME) else "unknown"
