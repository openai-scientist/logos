"""The bounded independent review loop: reviewers judge one object, a fixer repairs the findings
that are confirmed and blocking, and the loop ends after a fixed number of rounds."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from logos_contract import Anchor, Finding, FindingCategory
from logos_contract.base import FindingKind, Severity
from pydantic import BaseModel

from ..budget import BudgetExhausted, StageCapReached
from ..context import RunContext
from ..narrate import narrate
from .contract import Actor, Workspace
from .timing import emit_span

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
    #: The decision record the finding bears on: its id, or ``<kind>:<subject>`` of a premise
    #: that is missing (``decisions.address``). A reviewer shown the records must name one.
    record_id: str | None = None


#: When a reviewer runs: at the end of the stage (``end``), as soon as the object it judges is
#: stable while the rest of the stage goes on (``stable``), or never (``off``).
STARTS = ("end", "stable", "off")


@dataclass(frozen=True)
class Reviewer:
    name: str
    taxonomy: frozenset[str]
    review: Callable[[RunContext, Any], Awaitable[list[HarnessFinding]]]
    verify: Callable[[RunContext, HarnessFinding], Awaitable[Verification]]
    #: One of ``STARTS``. A ``stable`` reviewer judges the object once every contract item that
    #: covers it is met and no work is due to write it; its findings stand for that version of
    #: the object, and the end of the stage reviews it again only when the object changed since.
    start: str = "end"

    def __post_init__(self) -> None:
        if self.start not in STARTS:
            raise ValueError(f"reviewer {self.name!r}: start {self.start!r} is not one of {STARTS}")


@dataclass
class ReviewOutcome:
    findings: list[HarnessFinding] = field(default_factory=list)
    known_risks: list[HarnessFinding] = field(default_factory=list)
    rounds: int = 0
    #: Why the review ended before its rounds were done (the stage token cap), or ``None``.
    stopped: str | None = None


def _field_of(anchor: str) -> str:
    return anchor.partition(".")[2] or anchor


def emit_findings(ctx: RunContext, round_no: int, findings: Sequence[HarnessFinding]) -> None:
    """One ``<engine>.review.finding`` event for each finding of a round that its reviewer did not
    reject, so the researcher reads what the review found while it runs and at the next question,
    not only when the stage hands off. ``subject`` is the record the finding bears on (``H2`` of
    ``direction:H2#1``), empty when it names none."""
    for f in findings:
        if f.verification is Verification.rejected:
            continue
        subject = (f.record_id or "").partition(":")[2].partition("#")[0]
        ctx.emit(
            f"{ctx.engine_key}.review.finding",
            {
                "round": round_no,
                "anchor": f.anchor,
                "field": _field_of(f.anchor),
                "subject": subject,
                "record_id": f.record_id,
                "severity": f.severity.value,
                "category": f.category,
                "verification": f.verification.value if f.verification else None,
                "issue": f.failure_scenario or f.evidence,
                "evidence": f.evidence,
                "suggestion": f.fix or None,
            },
            summary=f"{f.severity.value.capitalize()} · {f.category}: "
            f"{(f.failure_scenario or f.evidence)[:200]}",
        )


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


async def _judge(ctx: RunContext, obj: Any, reviewer: Reviewer, sink: list[HarnessFinding]) -> None:
    """The well-formed findings of one reviewer, each verified by it, added to ``sink`` one by
    one as each is verified."""
    for finding in await reviewer.review(ctx, obj):
        if not finding.anchor.strip() or not finding.evidence.strip():
            continue
        if finding.category not in reviewer.taxonomy:
            continue
        verdict = await reviewer.verify(ctx, finding)
        sink.append(finding.model_copy(update={"verification": verdict}))


async def _round(
    ctx: RunContext,
    obj: Any,
    reviewers: Sequence[Reviewer],
    outcome: ReviewOutcome,
    pending: list[HarnessFinding],
    keep: Callable[[HarnessFinding], bool],
    together: bool = False,
    seeded: Mapping[str, list[HarnessFinding]] | None = None,
) -> list[HarnessFinding]:
    """The well-formed findings of every reviewer, each verified by the reviewer that raised it.
    Each finding joins ``outcome.findings`` (and ``pending``, when it is blocking) as soon as it is
    verified, so a stop in a later call loses none of them. ``together`` runs the reviewers at
    once; their findings join in the order of the reviewers, and a stop of one keeps what the
    others verified. A reviewer of ``seeded`` is not called: its verified findings of the same
    version of the object stand."""
    found: list[HarnessFinding] = []

    def take(sink: list[HarnessFinding]) -> None:
        for verified in sink:
            if not keep(verified):
                continue
            found.append(verified)
            outcome.findings.append(verified)
            if _is_blocking(verified):
                pending.append(verified)

    seeded = seeded or {}
    if not together:
        for reviewer in reviewers:
            if reviewer.name in seeded:
                take(list(seeded[reviewer.name]))
                continue
            sink: list[HarnessFinding] = []
            try:
                await _judge(ctx, obj, reviewer, sink)
            finally:
                take(sink)
        return found
    sinks: list[list[HarnessFinding]] = [list(seeded.get(r.name, [])) for r in reviewers]
    ended = await asyncio.gather(
        *(
            _judge(ctx, obj, reviewer, sink)
            for reviewer, sink in zip(reviewers, sinks, strict=True)
            if reviewer.name not in seeded
        ),
        return_exceptions=True,
    )
    for sink in sinks:
        take(sink)
    for error in ended:
        if isinstance(error, BaseException):
            raise error
    return found


@dataclass(frozen=True)
class Revision:
    """What one repair did: the top-level fields of the object whose text changed, and what its
    agent said back (why it changed what it did, or why it could not)."""

    changed: frozenset[str]
    reply: str = ""
    #: True when the agent stopped for lack of tokens or turns with a request still open.
    out_of_budget: bool = False


async def review_loop(
    ctx: RunContext,
    obj_name: str,
    ws: Workspace,
    reviewers: Sequence[Reviewer],
    fix: Callable[[list[HarnessFinding]], Awaitable[Revision]],
    max_rounds: int = 2,
    *,
    together: bool = False,
    seeded: Mapping[str, list[HarnessFinding]] | None = None,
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
    the finding is a known risk. A rerun starts with no recorded reviewer failure.

    ``together`` runs the reviewers of a round at once. In the first round a reviewer of
    ``seeded`` is not called again: its verified findings of the current version stand."""
    outcome = ReviewOutcome()
    pending: list[HarnessFinding] = []  # confirmed blocking findings no fix has answered yet
    awaiting: list[HarnessFinding] = []  # findings a fix answered that the next round must confirm
    if ws.get(REVIEWERS_FAILED):
        ws.put(REVIEWERS_FAILED, {}, Actor.code)
    try:
        await _rounds(
            ctx,
            obj_name,
            ws,
            reviewers,
            fix,
            max_rounds,
            outcome,
            pending,
            awaiting,
            together,
            seeded,
        )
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
    together: bool = False,
    seeded: Mapping[str, list[HarnessFinding]] | None = None,
) -> None:
    changed: set[str] = set()
    seen_facts: set[str] = set()
    for round_no in range(1, max_rounds + 1):
        outcome.rounds = round_no
        pending.clear()
        round_started = time.monotonic()

        # from round two a repeat of an unchanged field with no new computed fact is dropped
        keep = _keeper(round_no, changed, seen_facts)
        # failures of earlier rounds are set aside, so a failure in this round shows on its own
        earlier = dict(ws.get(REVIEWERS_FAILED) or {}) if awaiting else {}
        if earlier:
            ws.put(REVIEWERS_FAILED, {}, Actor.code)
        try:
            found = await _round(
                ctx,
                ws.get(obj_name),
                reviewers,
                outcome,
                pending,
                keep,
                together,
                seeded if round_no == 1 else None,
            )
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
        ms = round((time.monotonic() - round_started) * 1000)
        incomplete = bool(ws.get(REVIEWERS_FAILED))
        emit_findings(ctx, round_no, found)
        ctx.emit(
            f"{ctx.engine_key}.review",
            {
                "object": obj_name,
                "round": round_no,
                "findings": len(found),
                "blocking": len(blocking),
                "review_complete": not incomplete,
                "ms": ms,
            },
            summary=(
                narrate(
                    ctx, "review.incomplete", "The independent review did not receive every answer."
                )
                if incomplete
                else narrate(
                    ctx,
                    "review.blocking" if blocking else "review.clean",
                    f"Review round {round_no} of {obj_name}: {len(blocking)} blocking",
                    round=round_no,
                    findings=len(found),
                    blocking=len(blocking),
                )
            ),
        )
        if not blocking:
            break
        if round_no == max_rounds:
            _keep_risks(outcome, blocking)
            pending.clear()
            break
        changed = (await fix(blocking)).changed
        pending.clear()
        awaiting.extend(f for f in blocking if _touches(f.anchor, changed))
        _keep_risks(outcome, [f for f in blocking if not _touches(f.anchor, changed)])
        if not changed:  # the object is as it was: another round could keep no finding
            break


#: The workspace key that maps each object to the record of its review before a pinned action.
PRE_REVIEWS = "pre_reviews"


def _same_version(ws: Workspace, obj_name: str, record: dict[str, Any]) -> bool:
    """True when the object now equals the version the record reviewed."""
    versions = ws.versions(obj_name)
    index = record["version"] - 1
    return 0 <= index < len(versions) and versions[index] == ws.get(obj_name)


def reviewed_record(ws: Workspace, obj_name: str) -> dict[str, Any] | None:
    """The record of the review of the object's current version, or ``None`` when that version
    was not reviewed before a pinned action."""
    record = (ws.get(PRE_REVIEWS) or {}).get(obj_name)
    return record if record and _same_version(ws, obj_name, record) else None


def wire_findings(
    review: dict[str, Any],
    *,
    can_fix: bool,
    changed: Callable[[str, str], bool] = lambda anchor, evidence: False,
) -> list[Finding]:
    """The findings of a stage review as the wire carries them. Every known risk is blocking and
    open; no other finding is blocking, so the Platform's blocking findings are the stage's known
    risks, each once. A blocking finding that was repaired is not listed. A blocking finding that
    no reviewer confirmed keeps the reviewer's words but is listed as major. A rejected finding
    is not listed. ``can_fix`` is False when the stage has no repair for a finding: the finding
    then needs evidence or a tool, not a revision. ``changed(anchor, evidence)`` says that the
    stage's agent answered the challenge the finding made by changing the record: that finding is
    listed as closed, one it kept or left unanswered stays open."""
    known = [HarnessFinding.model_validate(r) for r in review.get("known_risks", [])]
    risk_keys = {(f.anchor, f.evidence) for f in known}
    others = []
    for raw in review.get("findings", []):
        f = HarnessFinding.model_validate(raw)
        if f.verification is Verification.rejected or (f.anchor, f.evidence) in risk_keys:
            continue
        if f.severity is Severity.blocking and f.verification is Verification.confirmed:
            continue  # repaired
        others.append(f)
    kind = FindingKind.fix if can_fix else FindingKind.needs_evidence
    wire: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for f in [*known, *others]:
        if (f.anchor, f.evidence) in seen:
            continue
        seen.add((f.anchor, f.evidence))
        severity = f.severity
        if severity is Severity.blocking and (f.anchor, f.evidence) not in risk_keys:
            severity = Severity.major
        try:
            category = FindingCategory(f.category)
        except ValueError:
            category = FindingCategory.other
        wire.append(
            Finding(
                finding_id=f"F{len(wire) + 1}",
                anchor=Anchor(locator=f.anchor),
                severity=severity,
                kind=kind,
                category=category,
                issue=f"{f.failure_scenario or f.evidence} (evidence: {f.evidence})",
                suggestion=f.fix or None,
                author="reviewer",
                open=not changed(f.anchor, f.evidence),
            )
        )
    return wire


def outcome_of(record: dict[str, Any]) -> dict[str, Any]:
    """The review summary of the step (rounds, findings, known risks, stop) from a record."""
    return {
        "rounds": record["rounds"],
        "findings": record["findings"],
        "known_risks": record["known_risks"],
        **({"stopped": record["stopped"]} if record.get("stopped") else {}),
    }


def _changed_fields(old: Any, new: Any) -> set[str] | None:
    """The top-level fields that differ between two versions, or ``None`` when they are not both
    objects and so the whole object counts as changed."""
    if not isinstance(old, dict) or not isinstance(new, dict):
        return None
    return {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}


#: What the researcher is asked to do with a list of findings: a reviewer can be wrong.
CHECK_THE_FINDINGS = (
    "A reviewer can be wrong, so check each point against your data and sources, then decide "
    "whether it changes your answer, and say why if you send it back."
)


#: A question shows this many findings, each cut near these limits; all stay in the record.
_FINDINGS_SHOWN = 3
_FINDING_LIMIT = 170
_FIX_LIMIT = 90


def short_text(text: str, limit: int) -> str:
    """``text`` on one line, cut at the last sentence end within ``limit``, or else at a word."""
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    head = line[: limit - 3]
    end = max(head.rfind(mark) for mark in (". ", "? ", "! "))
    return head[: end + 1] if end > 0 else head.rsplit(" ", 1)[0].rstrip(",;:") + "..."


def review_failure_lines(host: Any, failed: dict[str, str]) -> list[str]:
    return [
        narrate(
            host,
            "review.failed_reviewer",
            f"Independent review incomplete ({name}). {why}",
            reviewer=name,
            reason=why,
        )
        for name, why in failed.items()
    ]


def review_not_done(ws: Workspace, review: dict[str, Any] | None = None) -> str | None:
    """Why the stage's independent review did not run to its end, or None when it did: a reviewer
    that gave no answer (with its reason) and the limit that stopped it. Read from the records, so
    a hand-off, a question and a consultation all say the same thing."""
    stopped = (review or {}).get("stopped") or ws.review_stop_reason()
    parts = [f"{name}: {why}" for name, why in dict(ws.get(REVIEWERS_FAILED) or {}).items()]
    if stopped:
        parts.append(str(stopped))
    return "; ".join(parts) or None


def review_words(record: dict[str, Any], failed: dict[str, str]) -> str:
    """What the researcher reads before the decision: the confirmed findings of this version, or
    why the version was not reviewed. Plain sentences, no code names."""
    lines = []
    if record.get("skipped"):
        lines.append(
            "This version changed after the last review and was not re-reviewed, because the "
            "review rounds are used."
        )
    elif record["found"]:
        lines.append("An independent review found these problems in what you are about to fix:")
        found = record["found"]
        lines += [
            f"- {short_text(f['failure_scenario'], _FINDING_LIMIT)} "
            f"A change that would help: {short_text(f['fix'], _FIX_LIMIT)}"
            for f in found[:_FINDINGS_SHOWN]
        ]
        if len(found) > _FINDINGS_SHOWN:
            lines.append(f"- and {len(found) - _FINDINGS_SHOWN} more, kept with the known risks")
        lines.append("They stay known risks unless your answer addresses them.")
        lines.append(CHECK_THE_FINDINGS)
    elif not record.get("stopped") and not failed:
        lines.append("An independent review found no confirmed problem.")
    if record.get("stopped") and not record.get("skipped"):
        lines.append(f"The independent review did not finish: {record['stopped']}.")
    lines += [f"The review by {name} gave no answer: {why}." for name, why in failed.items()]
    return "\n".join(lines)


#: How the answer of a reviewed action that went back to the agent begins.
SENT_BACK = "The independent review found blocking problems in this version"


def return_blocking(ws: Workspace, obj_name: str, max_rounds: int) -> str:
    """The words that send the confirmed blocking findings of the current version back to the
    agent, once per version and only while a review round is left; "" otherwise. The record is
    marked, so a version that did not change is not sent back a second time."""
    store = dict(ws.get(PRE_REVIEWS) or {})
    record = store.get(obj_name)
    if record is None or record.get("returned") or not _same_version(ws, obj_name, record):
        return ""
    if record["rounds"] >= max_rounds:
        return ""
    blocking = [
        finding
        for finding in (HarnessFinding.model_validate(f) for f in record.get("found") or [])
        if _is_blocking(finding)
    ]
    if not blocking:
        return ""
    store[obj_name] = {**record, "returned": True}
    ws.put(PRE_REVIEWS, store, Actor.code)
    lines = [
        f"{f.anchor}: {short_text(f.evidence, 300)} Fix: {short_text(f.fix, 200)}" for f in blocking
    ]
    return (
        f"{SENT_BACK} and a review round is left, so the researcher was not asked and did not "
        "refuse. Repair them and call again. " + " ".join(lines)
    )


async def review_before(
    ctx: RunContext,
    obj_name: str,
    ws: Workspace,
    reviewers: Sequence[Reviewer],
    max_rounds: int,
) -> str:
    """Review the current version of ``obj_name`` once, before the researcher is asked to commit
    it, and return the findings in words. A version already reviewed is not reviewed again. A new
    version gets a scoped round (only findings on fields that changed, or with a new computed
    fact) while fewer than ``max_rounds`` rounds are used; after that it is not re-reviewed. There
    is no fix: a confirmed blocking finding stays a known risk. A stage cap or a reviewer that gives
    no answer is recorded and never raised; the run budget passes through. The model's text is
    shown as words and never becomes a number."""
    obj = ws.get(obj_name)
    if obj is None:
        return ""
    store = dict(ws.get(PRE_REVIEWS) or {})
    previous = store.get(obj_name)
    if previous is not None and _same_version(ws, obj_name, previous):
        return review_words(previous, dict(ws.get(REVIEWERS_FAILED) or {}))
    version = len(ws.history(obj_name))
    old = ws.versions(obj_name)[previous["version"] - 1] if previous else None
    changed = _changed_fields(old, obj) if previous else None
    carried = (
        [HarnessFinding.model_validate(r) for r in previous["known_risks"]] if previous else []
    )
    if previous is not None and previous["rounds"] >= max_rounds:
        record = {
            **{k: previous[k] for k in ("rounds", "findings", "known_risks")},
            "version": version,
            "found": [],
            "skipped": True,
            "stopped": "the changed version was not reviewed again",
        }
        store[obj_name] = record
        ws.put(PRE_REVIEWS, store, Actor.code)
        return review_words(record, dict(ws.get(REVIEWERS_FAILED) or {}))

    round_no = previous["rounds"] + 1 if previous else 1
    round_started = time.monotonic()
    outcome = ReviewOutcome(known_risks=carried, rounds=round_no)
    seen_facts = {
        f["computed_fact"]
        for f in (previous["findings"] if previous else [])
        if f.get("computed_fact")
    }
    # a scoped round needs to know which fields changed; whole objects count as all changed
    keep = _keeper(1 if changed is None else round_no, changed or set(), seen_facts)
    if ws.get(REVIEWERS_FAILED):
        ws.put(REVIEWERS_FAILED, {}, Actor.code)
    failed: dict[str, str] = {}
    pending: list[HarnessFinding] = []
    for reviewer in reviewers:
        try:
            await _round(ctx, obj, [reviewer], outcome, pending, keep)
        except StageCapReached as exc:
            outcome.stopped = str(exc)
            break
        except BudgetExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed reviewer is a gap, never a stop
            failed[reviewer.name] = f"{type(exc).__name__}: {str(exc)[:200]}"
    if failed:
        ws.put(REVIEWERS_FAILED, {**(ws.get(REVIEWERS_FAILED) or {}), **failed}, Actor.code)
    new = outcome.findings
    confirmed = [f for f in new if f.verification is Verification.confirmed]
    if changed is not None:
        outcome.known_risks = [f for f in carried if not _touches(f.anchor, changed)]
    _keep_risks(outcome, [f for f in confirmed if _is_blocking(f)])
    record = {
        "version": version,
        "rounds": round_no,
        "found": [f.model_dump(mode="json") for f in confirmed],
        "findings": [
            *(previous["findings"] if previous else []),
            *(f.model_dump(mode="json") for f in new),
        ],
        "known_risks": [f.model_dump(mode="json") for f in outcome.known_risks],
        **({"stopped": outcome.stopped} if outcome.stopped else {}),
    }
    store[obj_name] = record
    ws.put(PRE_REVIEWS, store, Actor.code)
    if not outcome.stopped:
        blocking = sum(1 for f in confirmed if _is_blocking(f))
        ms = round((time.monotonic() - round_started) * 1000)
        incomplete = bool(ws.get(REVIEWERS_FAILED))
        emit_findings(ctx, round_no, new)
        ctx.emit(
            f"{ctx.engine_key}.review",
            {
                "object": obj_name,
                "round": round_no,
                "findings": len(new),
                "blocking": blocking,
                "review_complete": not incomplete,
                "ms": ms,
            },
            summary=(
                narrate(
                    ctx, "review.incomplete", "The independent review did not receive every answer."
                )
                if incomplete
                else narrate(
                    ctx,
                    "review.blocking" if blocking else "review.clean",
                    f"Review round {round_no} of {obj_name}: {blocking} blocking",
                    round=round_no,
                    findings=len(new),
                    blocking=blocking,
                )
            ),
        )
    return review_words(record, dict(ws.get(REVIEWERS_FAILED) or {}))


#: The workspace key that maps each object to the record of its review by ``stable`` reviewers.
STABLE_REVIEWS = "stable_reviews"


def stable_findings(ws: Workspace, obj_name: str) -> dict[str, list[HarnessFinding]]:
    """The verified findings of each ``stable`` reviewer that judged the current version of the
    object, by reviewer name; empty when that version was not judged (the object changed since)."""
    record = (ws.get(STABLE_REVIEWS) or {}).get(obj_name)
    if not record or not _same_version(ws, obj_name, record):
        return {}
    return {
        name: [HarnessFinding.model_validate(f) for f in found]
        for name, found in record["by"].items()
    }


async def review_stable(
    ctx: RunContext, obj_name: str, ws: Workspace, reviewers: Sequence[Reviewer]
) -> None:
    """Judge the current version of ``obj_name`` once with ``reviewers``, at once, with no fix,
    and record each reviewer's verified findings against that version. A reviewer that gives no
    answer, or that a stage cap stops, is not recorded: the end of the stage calls it again. The
    run budget passes through."""
    obj = ws.get(obj_name)
    if obj is None:
        return
    version = len(ws.history(obj_name))
    started = time.monotonic()
    sinks: list[list[HarnessFinding]] = [[] for _ in reviewers]
    ended = await asyncio.gather(
        *(_judge(ctx, obj, r, sink) for r, sink in zip(reviewers, sinks, strict=True)),
        return_exceptions=True,
    )
    by: dict[str, list[dict[str, Any]]] = {}
    for reviewer, sink, error in zip(reviewers, sinks, ended, strict=True):
        if isinstance(error, BudgetExhausted):
            raise error
        if isinstance(error, BaseException):
            continue
        by[reviewer.name] = [f.model_dump(mode="json") for f in sink]
    store = dict(ws.get(STABLE_REVIEWS) or {})
    store[obj_name] = {"version": version, "by": by}
    ws.put(STABLE_REVIEWS, store, Actor.code)
    found = [f for sink in sinks for f in sink]
    blocking = sum(1 for f in found if _is_blocking(f))
    ms = round((time.monotonic() - started) * 1000)
    emit_span(ctx, "review", f"stable:{obj_name}", ms)
    ctx.emit(
        f"{ctx.engine_key}.review",
        {
            "object": obj_name,
            "round": 0,
            "findings": len(found),
            "blocking": blocking,
            "ms": ms,
        },
        summary=narrate(
            ctx,
            "review.stable.blocking" if blocking else "review.stable.clean",
            f"Review of {obj_name} once it was stable: {blocking} blocking",
            blocking=blocking,
        ),
    )
