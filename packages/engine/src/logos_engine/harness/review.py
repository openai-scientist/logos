"""The bounded independent review loop: reviewers judge one object, a fixer repairs the findings
that are confirmed and blocking, and the loop ends after a fixed number of rounds."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from logos_contract.base import Severity
from pydantic import BaseModel

from ..context import RunContext
from .contract import Workspace


class Verification(StrEnum):
    confirmed = "confirmed"
    plausible = "plausible"
    rejected = "rejected"


class HarnessFinding(BaseModel):
    category: str
    severity: Severity
    anchor: str  # <object>.<field>
    evidence: str
    failure_scenario: str
    fix: str
    computed_fact: str | None = None
    verification: Verification | None = None


@dataclass(frozen=True)
class Reviewer:
    name: str
    taxonomy: frozenset[str]
    review: Callable[[RunContext, Any], Awaitable[list[HarnessFinding]]]
    verify: Callable[[RunContext, HarnessFinding], Awaitable[Verification]]


@dataclass
class ReviewOutcome:
    findings: list[HarnessFinding] = field(default_factory=list)
    known_risks: list[HarnessFinding] = field(default_factory=list)
    rounds: int = 0


def _field_of(anchor: str) -> str:
    return anchor.partition(".")[2] or anchor


def _touches(anchor: str, changed: set[str]) -> bool:
    name = _field_of(anchor)
    return name in changed or name.split(".")[0] in changed


def _is_blocking(finding: HarnessFinding) -> bool:
    return finding.severity is Severity.blocking and finding.verification is Verification.confirmed


def _keep_risks(outcome: ReviewOutcome, risks: list[HarnessFinding]) -> None:
    """Add known risks, one per anchor and evidence."""
    seen = {(f.anchor, f.evidence) for f in outcome.known_risks}
    for risk in risks:
        if (risk.anchor, risk.evidence) not in seen:
            seen.add((risk.anchor, risk.evidence))
            outcome.known_risks.append(risk)


async def _round(ctx: RunContext, obj: Any, reviewers: Sequence[Reviewer]) -> list[HarnessFinding]:
    """The well-formed findings of every reviewer, each verified by the reviewer that raised it."""
    kept: list[HarnessFinding] = []
    for reviewer in reviewers:
        for finding in await reviewer.review(ctx, obj):
            if not finding.anchor.strip() or not finding.evidence.strip():
                continue
            if finding.category not in reviewer.taxonomy:
                continue
            verdict = await reviewer.verify(ctx, finding)
            kept.append(finding.model_copy(update={"verification": verdict}))
    return kept


async def review_loop(
    ctx: RunContext,
    obj_name: str,
    ws: Workspace,
    reviewers: Sequence[Reviewer],
    fix: Callable[[list[HarnessFinding]], Awaitable[set[str]]],
    max_rounds: int = 2,
) -> ReviewOutcome:
    """Up to ``max_rounds`` rounds. A finding with no anchor or evidence, or a category outside its
    reviewer's taxonomy, is dropped. Only confirmed blocking findings reach ``fix``, which returns
    the fields it changed. From round two a finding stays only when its field changed or it brings
    a computed fact no earlier round had; a repeat of an unchanged field is dropped. The blocking
    findings still open are known risks: a blocking finding whose field the fix did not change
    becomes one at once, and the blocking findings of the last round follow. A fix that changes
    no field ends the loop."""
    outcome = ReviewOutcome()
    changed: set[str] = set()
    seen_facts: set[str] = set()
    for round_no in range(1, max_rounds + 1):
        outcome.rounds = round_no
        found = await _round(ctx, ws.get(obj_name), reviewers)
        if round_no > 1:
            found = [
                f
                for f in found
                if _touches(f.anchor, changed)
                or (f.computed_fact is not None and f.computed_fact not in seen_facts)
            ]
        seen_facts |= {f.computed_fact for f in found if f.computed_fact is not None}
        outcome.findings.extend(found)
        blocking = [f for f in found if _is_blocking(f)]
        ctx.emit(
            f"{ctx.engine_key}.review",
            {
                "object": obj_name,
                "round": round_no,
                "findings": len(found),
                "blocking": len(blocking),
            },
            summary=f"Review round {round_no} of {obj_name}: {len(blocking)} blocking",
        )
        if not blocking:
            break
        if round_no == max_rounds:
            _keep_risks(outcome, blocking)
            break
        changed = await fix(blocking)
        _keep_risks(outcome, [f for f in blocking if not _touches(f.anchor, changed)])
        if not changed:  # the object is as it was: another round could keep no finding
            break
    return outcome
