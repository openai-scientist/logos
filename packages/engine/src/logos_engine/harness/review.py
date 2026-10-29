"""The bounded independent review loop: reviewers judge one object, a fixer repairs the findings
that are confirmed and blocking, and the loop ends after a fixed number of rounds."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from logos_contract.base import Severity
from pydantic import BaseModel

from ..budget import StageCapReached
from ..context import RunContext
from .contract import Actor, Workspace

#: The workspace key that maps each reviewer that gave no answer to the reason.
REVIEWERS_FAILED = "reviewers_failed"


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
    #: Why the review ended before its rounds were done (the stage token cap), or ``None``.
    stopped: str | None = None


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


def _keeper(
    round_no: int, changed: set[str], seen_facts: set[str]
) -> Callable[[HarnessFinding], bool]:
    def keep(finding: HarnessFinding) -> bool:
        return (
            round_no == 1
            or _touches(finding.anchor, changed)
            or (finding.computed_fact is not None and finding.computed_fact not in seen_facts)
        )

    return keep


async def _round(
    ctx: RunContext,
    obj: Any,
    reviewers: Sequence[Reviewer],
    outcome: ReviewOutcome,
    pending: list[HarnessFinding],
    keep: Callable[[HarnessFinding], bool],
) -> list[HarnessFinding]:
    """The well-formed findings of every reviewer, each verified by the reviewer that raised it.
    Each finding joins ``outcome.findings`` (and ``pending``, when it is blocking) as soon as it is
    verified, so a stop in a later call loses none of them."""
    found: list[HarnessFinding] = []
    for reviewer in reviewers:
        for finding in await reviewer.review(ctx, obj):
            if not finding.anchor.strip() or not finding.evidence.strip():
                continue
            if finding.category not in reviewer.taxonomy:
                continue
            verdict = await reviewer.verify(ctx, finding)
            verified = finding.model_copy(update={"verification": verdict})
            if not keep(verified):
                continue
            found.append(verified)
            outcome.findings.append(verified)
            if _is_blocking(verified):
                pending.append(verified)
    return found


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
    no field ends the loop. When the stage token cap is reached inside the loop, the loop returns
    what it has (every finding verified so far, and the blocking ones still open as known risks) and
    says why in ``stopped``. A blocking finding whose field the fix changed is resolved only when
    the next round runs to its end: when that round stops, or a reviewer gives no answer in it,
    the finding is a known risk. A rerun starts with no recorded reviewer failure."""
    outcome = ReviewOutcome()
    pending: list[HarnessFinding] = []  # confirmed blocking findings no fix has answered yet
    awaiting: list[HarnessFinding] = []  # findings a fix answered that the next round must confirm
    if ws.get(REVIEWERS_FAILED):
        ws.put(REVIEWERS_FAILED, {}, Actor.code)
    try:
        await _rounds(ctx, obj_name, ws, reviewers, fix, max_rounds, outcome, pending, awaiting)
    except StageCapReached as exc:
        # the stage ends on what the review found so far; the run budget is another limit (the
        # Platform's budget pause) and passes through
        _keep_risks(outcome, [*awaiting, *pending])
        outcome.stopped = str(exc)
    return outcome


async def _rounds(
    ctx: RunContext,
    obj_name: str,
    ws: Workspace,
    reviewers: Sequence[Reviewer],
    fix: Callable[[list[HarnessFinding]], Awaitable[set[str]]],
    max_rounds: int,
    outcome: ReviewOutcome,
    pending: list[HarnessFinding],
    awaiting: list[HarnessFinding],
) -> None:
    changed: set[str] = set()
    seen_facts: set[str] = set()
    for round_no in range(1, max_rounds + 1):
        outcome.rounds = round_no
        pending.clear()

        # from round two a repeat of an unchanged field with no new computed fact is dropped
        keep = _keeper(round_no, changed, seen_facts)
        # failures of earlier rounds are set aside, so a failure in this round shows on its own
        earlier = dict(ws.get(REVIEWERS_FAILED) or {}) if awaiting else {}
        if earlier:
            ws.put(REVIEWERS_FAILED, {}, Actor.code)
        try:
            found = await _round(ctx, ws.get(obj_name), reviewers, outcome, pending, keep)
        finally:
            this_round = dict(ws.get(REVIEWERS_FAILED) or {}) if awaiting else {}
            if earlier:
                ws.put(REVIEWERS_FAILED, {**earlier, **this_round}, Actor.code)
        if awaiting:
            if this_round:
                _keep_risks(outcome, awaiting)
            awaiting.clear()
        seen_facts |= {f.computed_fact for f in found if f.computed_fact is not None}
        blocking = list(pending)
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
            pending.clear()
            break
        changed = await fix(blocking)
        pending.clear()
        awaiting.extend(f for f in blocking if _touches(f.anchor, changed))
        _keep_risks(outcome, [f for f in blocking if not _touches(f.anchor, changed)])
        if not changed:  # the object is as it was: another round could keep no finding
            break
