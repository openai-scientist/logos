"""The level a claim may carry: the lowest of what the design allowed, how the rows were used and
what changed after the lock.

- The design: a Protocol locked as an exploration gives leads only.
- The rows: a confirmation is made once, on rows nobody looked at: the sealed part opened once for
  the family, or every row with the main relation hidden until the lock (the design's ceiling,
  ``logos_design.ceiling``). A blind analysis of every row confirms nothing when rows were sealed:
  it reads them under another name. The development rows of a design that confirms on the sealed
  part chose the plan's details: what they show is a lead.
- The deviations: each is recorded with what changed, why and when (Chambers & Tzavella 2022;
  Willroth & Atherton 2024). One that changes the test after a result was seen makes the result
  an exploration, once the family was read (``family.after_reading``); one decided before any
  result is reported and keeps the level.
- The checks: a run whose code does not do what the Protocol says, or whose result an
  independent computation does not reproduce, is not used for a claim: the first is not usable,
  the second a lead with both numbers told (``recount``)."""

from __future__ import annotations

from typing import Literal

from logos_design.model import Protocol
from pydantic import BaseModel, ConfigDict, Field

from logos_execution.plan import Part

Level = Literal["confirmation", "exploration", "not_usable"]


class Deviation(BaseModel):
    """A change from the locked Protocol, recorded when it is made."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    design: str
    what: str = Field(min_length=1)
    why: str = Field(min_length=1)
    #: whether a result of this design had been seen when it was decided
    after_results: bool
    #: whether it changes a test, the rows, the metric or the rule (else: reported only)
    changes_test: bool
    by: str
    at: str
    #: when the researcher last reworded it: the record keeps the earlier words, the package
    #: reports these (I16: the why of a deviation named the platform's internals, and Methods
    #: printed them)
    revised_at: str | None = None


class Label(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    level: Level
    reasons: list[str]
    #: what the conclusion takes as given (the ceiling's conditions), whatever its level
    conditions: list[str] = []


def size_unconfirmed(protocol: Protocol) -> str | None:
    """What a conclusion says of a size that matters the researcher never confirmed."""
    own = any(c.field == "sesoi" and c.set_by == "agent" for c in protocol.choices)
    if protocol.analysis.rule.sesoi is None or not own:
        return None
    return ("The size that matters is the assistant's own choice, which the researcher did not "
            "confirm: another size could change what is concluded.")  # fmt: skip


def label(
    protocol: Protocol,
    part: Part,
    *,
    deviations: list[Deviation] = (),  # type: ignore[assignment]
    code_check: str = "passed",
    seal_opened_before: bool = False,
) -> Label:
    reasons: list[str] = []
    if code_check != "passed":
        return Label(
            level="not_usable",
            reasons=["The run's code did not do what the Protocol says (the code check failed)."],
        )
    level: Level = "exploration" if protocol.level == "exploration" else "confirmation"
    if level == "exploration":
        reasons.append("The design was locked as an exploration: its answer holds for "
                       "these rows and was not checked on others.")
        reasons += _goal_open(protocol)
    basis = protocol.ceiling.basis if protocol.ceiling is not None else None
    if level == "confirmation":
        if basis == "sealed_part" and part == "development":
            level = "exploration"
            reasons.append(
                "The development rows chose the plan's details; the claim is read on the "
                "sealed rows."
            )
        elif basis == "sealed_part" and seal_opened_before:
            level = "exploration"
            reasons.append("The sealed rows had been opened before this confirmation.")
        elif basis == "blind_all_rows" and _kept(protocol):
            level = "exploration"
            reasons.append(
                "Rows were sealed for a confirmation, and this plan reads every row in their "
                "place: they were already read, or another plan holds them."
            )
        elif basis is None:
            level = "exploration"
            reasons.append("No rows were kept unseen for a confirmation.")
        else:
            reasons.append(
                "Confirmed once on the sealed rows."
                if basis == "sealed_part"
                else "Confirmed on every row, the main relation hidden until the lock."
            )
            if basis == "sealed_part" and protocol.question.looked == "after":
                reasons.append(
                    "Stated after looking at the open rows; tested on rows nobody had read."
                )
    if early := sum(d.changes_test and not d.after_results for d in deviations):
        reasons.append(f"{early} deviation(s) decided before any result, reported.")
    return Label(
        level=level,
        reasons=reasons,
        conditions=[
            *(protocol.ceiling.conditions if protocol.ceiling is not None else []),
            *([said] if (said := size_unconfirmed(protocol)) else []),
        ],
    )


def _kept(protocol: Protocol) -> int:
    """How many rows the data stage kept aside for a confirmation."""
    return protocol.data.sealed.rows if protocol.data.sealed is not None else 0


def _goal_open(protocol: Protocol) -> list[str]:
    """The confirmation an exploration leaves unanswered: the goal, the level reached and the work
    still missing stay apart in the report. What the question asked for (``Protocol.received``)
    is the first goal; the sealed rows stand for it when the question handed on none. A question
    that asked for an exploration, or for a confirmation on other data, leaves nothing open."""
    if protocol.question_type in ("explore", "cluster"):
        return []
    rows = _kept(protocol)
    asked = next((r for r in protocol.received if r.kind == "rows"), None)
    if not rows and asked is None:
        return []
    if asked is not None and (asked.state == "kept" or asked.asked == "new data or a replication"):
        return []
    goal = f"The confirmation the {'question asked' if asked else f'study kept {rows} sealed rows'}"
    if seen := protocol.data.sealed_seen():
        return [f"{goal} for can no longer be made on this data, and needs new rows. {seen}"]
    held = f"the {rows} sealed rows stay unopened" if rows else "no rows were kept unseen for it"
    said = f"{goal} for is still open: {held}, and this exploration does not answer it."
    nobody = any(c.field == "level" and c.set_by in ("platform", "agent") for c in protocol.choices)
    if protocol.ceiling is not None and protocol.ceiling.level == "confirmation":
        said += (
            " The data allow it: nobody chose the exploration this plan was locked as."
            if nobody
            else " The data allowed it: the plan was locked as an exploration by choice"
            + (", which changed the goal the question set." if asked else ".")
        )
    if protocol.data.unmet:
        missing = "; ".join(f"{u.name}: {u.why}" for u in protocol.data.unmet)
        said += f" What it still needs from the data stage: {missing}."
    return [said]
