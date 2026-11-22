"""The one rule for a random assignment of the exposure: when the records hold it, which rivals
it closes. The experiment design stage (the plan's rivals), the execution stage (the assessment's
open rivals) and the finding (its claim kind) all read it here, so ``rivals_open`` and the claim
kind never disagree."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff_decisions import ASSIGNMENT, ASSIGNMENTS, Decision, in_force

__all__ = [
    "ASSIGNMENT_RULES_OUT",
    "assigned_at_random",
    "closed_by_assignment",
    "unclosed",
]

#: The kinds of rival an assignment the documents state rules out: nothing chose the exposure,
#: so no cause of it, measured or not, and not the outcome, runs back to it.
ASSIGNMENT_RULES_OUT = ("confounder", "reverse_order")


def assigned_at_random(records: Sequence[Decision], hid: str) -> Decision | None:
    """The record that settles that the exposure of ``hid`` was assigned at random, or None. A
    record settles it when the researcher confirmed it, or when it stands on a passage code
    found in a document (a proposed record, one the agent wrote without such a passage, settles
    nothing)."""
    found = in_force(records, ASSIGNMENT, hid) if records else None
    if found is None or found.value not in ASSIGNMENTS:
        return None
    if found.status == "confirmed":
        return found
    if found.status == "standing" and any(r.startswith("passage:") for r in found.evidence_refs):
        return found
    return None


def closed_by_assignment(records: Sequence[Decision], hid: str, rival: Mapping[str, Any]) -> bool:
    """Whether the records hold a random assignment of the exposure of ``hid`` and ``rival`` is a
    kind it rules out. Adjusting for a variable never closes a rival this way."""
    return (
        rival.get("kind") in ASSIGNMENT_RULES_OUT and assigned_at_random(records, hid) is not None
    )


def unclosed(
    records: Sequence[Decision], hid: str, rivals: Sequence[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The rivals still open: not handled by the design and not closed by the assignment."""
    return [r for r in rivals if not r.get("handled") and not closed_by_assignment(records, hid, r)]
