"""The level a claim may carry: the lowest of what the design allowed, how the rows were used and
what changed after the lock.

- The design: a Protocol locked as an exploration gives leads only.
- The rows: a confirmation is made once, on rows nobody looked at: the sealed part opened once
  for the family, or every row with the main relation hidden until the lock (the design's
  ceiling, ``logos_design.ceiling``). The development rows of a design that confirms on the
  sealed part chose the plan's details: what they show is a lead.
- The deviations: each is recorded with what changed, why and when (Chambers & Tzavella 2022;
  Willroth & Atherton 2024). One that changes the test after a result was seen makes the result
  an exploration; one decided before any result is reported and keeps the level.
- The checks: a run whose code does not do what the Protocol says, or whose result an
  independent computation does not reproduce, is not used for a claim."""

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
    what: str = Field(min_length=5)
    why: str = Field(min_length=20)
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


def label(
    protocol: Protocol,
    part: Part,
    *,
    deviations: list[Deviation] = (),  # type: ignore[assignment]
    code_check: str = "passed",
    recompute: Literal["match", "mismatch", "unproven"] | None = None,
    seal_opened_before: bool = False,
) -> Label:
    reasons: list[str] = []
    if code_check != "passed":
        return Label(
            level="not_usable",
            reasons=["The run's code did not do what the Protocol says (the code check failed)."],
        )
    if recompute == "mismatch":
        return Label(
            level="not_usable",
            reasons=["An independent computation from the locked plan gave another result."],
        )
    level: Level = "exploration" if protocol.level == "exploration" else "confirmation"
    if level == "exploration":
        reasons.append("The design was locked as an exploration: its results are leads.")
    basis = protocol.ceiling.basis if protocol.ceiling is not None else None
    if level == "confirmation":
        if basis == "sealed_part" and part == "development":
            level = "exploration"
            reasons.append(
                "The development rows chose the plan's details: their result is a lead; the "
                "claim is read on the sealed rows."
            )
        elif basis == "sealed_part" and seal_opened_before:
            level = "exploration"
            reasons.append("The sealed rows had been opened before this confirmation.")
        elif basis is None:
            level = "exploration"
            reasons.append("No rows were kept unseen for a confirmation.")
        else:
            reasons.append(
                "Confirmed once on the sealed rows."
                if basis == "sealed_part"
                else "Confirmed on every row, the main relation hidden until the lock."
            )
    mine = [d for d in deviations if d.design and d.changes_test]
    late = [d for d in mine if d.after_results]
    if late and level == "confirmation":
        level = "exploration"
        reasons.append(
            f"{len(late)} deviation(s) changed a test after a result was seen: an exploration."
        )
    elif mine:
        reasons.append(f"{len(mine)} deviation(s) decided before any result, reported.")
    if recompute == "unproven":
        reasons.append("The independent computation could not reproduce this kind of result.")
    return Label(level=level, reasons=reasons)
