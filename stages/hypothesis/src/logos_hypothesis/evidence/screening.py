"""Screening of the records against the protocol's eligibility criteria.

The first screener decides every record that has an abstract. In a review of at most
``screening_dual_limit`` records a second, independent screener decides every one of them too (the
Cochrane rapid-review guidance asks for dual screening when a search yields a few hundred
records); in a larger review it decides every fifth record, and every other record of the call
when kappa is below the target of the settings. When the two disagree a third screener settles it.
Code computes Cohen's kappa over the pairs and publishes it with the target and the 2x2 counts, so
the reader sees how far the screeners agreed. A record with no abstract is looked up by DOI in the
other sources; one still without an abstract is read on its title alone, is never included, and is
kept as not read in full."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.literature.models import LiteraturePort

from .models import (
    ExclusionReason,
    Protocol,
    Record,
    Screener,
    Screening,
    ScreeningDecision,
)
from .search import build_prisma

SCREEN = ActionType(name="hypothesis.screen", group=ActionGroup.content_judgment)

#: The reasons a screener may give. Code alone excludes a retracted record.
REASONS = [reason.value for reason in ExclusionReason if reason is not ExclusionReason.retracted]

_RULES = (
    "Answer with one decision for every record shown, and no other record: record_id, include "
    "(true or false), score (0 to 1, your confidence in your own decision) and reason. When "
    "include is false, reason is required and is exactly one of: " + ", ".join(REASONS) + ". "
    "When include is true, reason must be null. Judge from the title, year and abstract only. A "
    "record whose abstract is empty is judged from its title alone: answer include true only when "
    "the title alone fits the criteria; code keeps such a record as not read in full and never "
    "includes it. " + RULE
)
FIRST_SYSTEM = (
    "You are the first screener of a rapid review. You decide, record by record, whether a paper "
    "meets the protocol's eligibility criteria. " + _RULES
)
SECOND_SYSTEM = (
    "You are an independent second screener of a rapid review. You decide, record by record, "
    "whether a paper meets the protocol's eligibility criteria. You have not seen any other "
    "screener's decision. " + _RULES
)
THIRD_SYSTEM = (
    "You settle a disagreement in a rapid review. Two screeners decided differently on whether "
    "one paper meets the protocol's eligibility criteria. You see both decisions. Weigh them "
    "against the criteria and the abstract, then decide; your decision is final. " + _RULES
)


class _Decision(BaseModel):
    record_id: str
    include: bool
    score: float = Field(ge=0, le=1)
    reason: str | None = None


class _Answer(BaseModel):
    decisions: list[_Decision]


class ScreenArgs(BaseModel):
    record_ids: list[str] = []


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Agreement of two screeners beyond chance; None for fewer than two pairs or when chance
    agreement is complete."""
    n = len(pairs)
    if n < 2:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    first_yes = sum(1 for a, _ in pairs if a) / n
    second_yes = sum(1 for _, b in pairs if b) / n
    expected = first_yes * second_yes + (1 - first_yes) * (1 - second_yes)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def _problems(answer: _Answer, expected: list[str]) -> list[str]:
    problems: list[str] = []
    seen = [d.record_id for d in answer.decisions]
    missing = [i for i in expected if i not in seen]
    extra = sorted({i for i in seen if i not in expected})
    repeated = sorted({i for i in seen if seen.count(i) > 1})
    if missing:
        problems.append(f"no decision for record(s): {', '.join(missing)}")
    if extra:
        problems.append(f"decision for record(s) that were not shown: {', '.join(extra)}")
    if repeated:
        problems.append(f"more than one decision for record(s): {', '.join(repeated)}")
    for d in answer.decisions:
        if d.include and d.reason is not None:
            problems.append(f"record {d.record_id} is included, so its reason must be null")
        elif not d.include and d.reason is None:
            problems.append(f"record {d.record_id} is excluded, so it needs a reason")
        elif d.reason is not None and d.reason not in REASONS:
            problems.append(
                f"record {d.record_id}: reason {d.reason!r} is not one of {', '.join(REASONS)}"
            )
    return problems


def _finish(expected: list[str]) -> Finish[_Answer]:
    def check(answer: _Answer, trace: Trace) -> list[str]:
        return _problems(answer, expected)

    return Finish(_Answer, check)


def _task(
    protocol: Protocol,
    records: list[Record],
    nonce: str,
    earlier: dict[str, list[dict]] | None = None,
):
    items = []
    for record in records:
        item: dict[str, Any] = {
            "record_id": record.record_id,
            "title": frame(record.title, nonce),
            "year": record.year,
            "abstract": frame(record.abstract, nonce),
        }
        if earlier is not None:
            item["earlier_decisions"] = earlier[record.record_id]
        items.append(item)
    return {
        "question": protocol.question,
        "peco": protocol.peco.model_dump(mode="json"),
        "inclusion": protocol.inclusion,
        "exclusion": protocol.exclusion,
        "exclusion_reasons": REASONS,
        "records": items,
    }


async def _decide(
    ctx: Any,
    name: str,
    role: str,
    system: str,
    protocol: Protocol,
    records: list[Record],
    screener: Screener,
    earlier: dict[str, list[dict]] | None = None,
) -> list[ScreeningDecision] | str:
    """The decisions of one screener on ``records``, or the plain reason the call gave none."""
    ids = [r.record_id for r in records]
    result = await run_call(
        ctx,
        name,
        role=role,
        system=system,
        task=_task(protocol, records, nonce_for(ctx, name), earlier),
        finish=_finish(ids),
    )
    if result.output is None:
        return f"the {screener} screener gave no valid answer: {'; '.join(result.problems)}"
    by_id = {d.record_id: d for d in result.output.decisions}
    return [
        ScreeningDecision(
            record_id=i,
            screener=screener,
            include=by_id[i].include,
            score=by_id[i].score,
            reason=ExclusionReason(by_id[i].reason) if by_id[i].reason else None,
        )
        for i in ids
    ]


def _batches(items: list[Record], size: int) -> list[list[Record]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _shown(decision: ScreeningDecision) -> dict[str, Any]:
    return {
        "include": decision.include,
        "score": decision.score,
        "reason": decision.reason.value if decision.reason else None,
    }


# An amendment of these fields alone changes where the review searches or why it changed, not what
# is eligible.
_SEARCH_FIELDS = {"version", "locked", "sources", "search_strings", "amendment_reason"}


def _criteria(protocol: Protocol) -> dict[str, Any]:
    return protocol.model_dump(mode="json", exclude=_SEARCH_FIELDS)


def valid_versions(ws: Workspace, protocol: Protocol) -> set[int]:
    """The protocol versions a screening may come from: those with the eligibility criteria of
    ``protocol``. A record screened against one of them is not screened again."""
    criteria = _criteria(protocol)
    same = {
        p.version
        for p in (Protocol.model_validate(raw) for raw in ws.versions("protocol"))
        if _criteria(p) == criteria
    }
    return same | {protocol.version}


#: Every this-many-th record of a large review is screened by two screeners: a fifth, the least
#: share the Cochrane rapid-review guidance (recommendation 8) names.
DUAL_EVERY = 5


def _pairs(decision_lists: list[list[ScreeningDecision]]) -> list[tuple[bool, bool]]:
    pairs = []
    for decisions in decision_lists:
        first = next((d for d in decisions if d.screener == "first"), None)
        second = next((d for d in decisions if d.screener == "second"), None)
        if first and second:
            pairs.append((first.include, second.include))
    return pairs


def _kappa_of(screenings: list[Screening]) -> float | None:
    return cohen_kappa(_pairs([s.decisions for s in screenings]))


def _abstracts_by_doi(records: list[Record], papers: list[Any]) -> dict[str, str]:
    """The abstract that another source gave for each record, by record id."""
    by_doi = {p.doi.lower(): p.abstract for p in papers if p.doi and p.abstract.strip()}
    return {r.record_id: by_doi[r.doi.lower()] for r in records if r.doi.lower() in by_doi}


async def _screen(
    ctx: Any, args: ScreenArgs, literature: Callable[[Any], LiteraturePort]
) -> dict[str, Any]:
    ws = current_workspace()
    raw = ws.get("protocol")
    if raw is None:
        return {"error": "There is no protocol yet. Write and lock the protocol first."}
    protocol = Protocol.model_validate(raw)
    if not protocol.locked:
        return {"error": "The protocol is not locked. Lock it before screening."}
    records = [Record.model_validate(r) for r in ws.get("records") or []]
    screened = [Screening.model_validate(s) for s in ws.get("screening") or []]
    # A record screened against a version with other eligibility criteria is screened again.
    valid = valid_versions(ws, protocol)
    done = {s.record_id for s in screened if s.protocol_version in valid}
    known = {r.record_id for r in records}

    if args.record_ids:
        unknown = [i for i in args.record_ids if i not in known]
        if unknown:
            return {"error": f"Unknown record id(s): {', '.join(unknown)}."}
        again = [i for i in args.record_ids if i in done]
        if again:
            return {"error": f"Record(s) already screened: {', '.join(again)}."}
        wanted = set(args.record_ids)
        todo = [r for r in records if r.record_id in wanted]
    else:
        todo = [r for r in records if r.record_id not in done]
    if not todo:
        return {"error": "Every record already has a screening."}

    size = ctx.settings.screening_batch
    decisions: dict[str, list[ScreeningDecision]] = {}

    # Code excludes a retracted record; no screener reads it.
    live = [r for r in todo if not r.is_retracted]
    for record in todo:
        if record.is_retracted:
            decisions[record.record_id] = [
                ScreeningDecision(
                    record_id=record.record_id,
                    screener="first",
                    include=False,
                    score=0,
                    reason=ExclusionReason.retracted,
                )
            ]

    # A record with no abstract is asked of the other sources by DOI before it is read.
    blank = [r for r in live if not r.abstract.strip() and r.doi]
    found: dict[str, str] = {}
    if blank:
        report = await literature(ctx).lookup([r.doi for r in blank])
        found = _abstracts_by_doi(blank, report.papers)
    if found:
        todo = [
            r.model_copy(update={"abstract": found[r.record_id]}) if r.record_id in found else r
            for r in todo
        ]
        live = [r for r in todo if not r.is_retracted]
        updated = {r.record_id: r for r in todo}
        ws.put(
            "records",
            [updated.get(r.record_id, r).model_dump(mode="json") for r in records],
            Actor.code,
        )
    judged = [r for r in live if r.abstract.strip()]
    titled = [r for r in live if not r.abstract.strip()]

    for stem, group in (("screen-first", judged), ("screen-title", titled)):
        for n, batch in enumerate(_batches(group, size), start=1):
            got = await _decide(ctx, f"{stem}-{n}", "stage", FIRST_SYSTEM, protocol, batch, "first")
            if isinstance(got, str):
                return {"error": got}
            for d in got:
                decisions[d.record_id] = [d]

    by_id = {r.record_id: r for r in judged}
    target = ctx.settings.screening_kappa_target
    limit = ctx.settings.screening_dual_limit
    ws.put("screening_kappa_target", target, Actor.code)
    ws.put("screening_dual_limit", limit, Actor.code)
    # A small review has every record screened twice; a large one every fifth, picked by position,
    # so the share is exact and no hash decides it.
    checked = {r.record_id for r in (judged if len(records) <= limit else judged[::DUAL_EVERY])}

    async def second_screen(records: list[Record]) -> str | None:
        for n, batch in enumerate(_batches(records, size), start=1):
            got = await _decide(
                ctx, f"screen-second-{n}", "review", SECOND_SYSTEM, protocol, batch, "second"
            )
            if isinstance(got, str):
                return got
            for d in got:
                decisions[d.record_id].append(d)
        return None

    failure = await second_screen([r for r in judged if r.record_id in checked])
    if failure:
        return {"error": failure}
    # Low agreement: the guidance asks for dual screening until the agreement is good, so the
    # second screener decides every other record of this call too.
    redone = {r.record_id for r in todo}
    kept = [s.decisions for s in screened if s.record_id not in redone]
    agreement = cohen_kappa(_pairs([*kept, *decisions.values()]))
    escalated = False
    if agreement is not None and agreement < target:
        rest = [r for r in judged if r.record_id not in checked]
        failure = await second_screen(rest)
        if failure:
            return {"error": failure}
        checked |= {r.record_id for r in rest}
        escalated = bool(rest)

    for record_id in sorted(checked, key=list(by_id).index):
        first, second = decisions[record_id][:2]
        if first.include == second.include:
            continue
        earlier = {record_id: [_shown(first), _shown(second)]}
        got = await _decide(
            ctx,
            f"screen-third-{record_id}",
            "review",
            THIRD_SYSTEM,
            protocol,
            [by_id[record_id]],
            "third",
            earlier,
        )
        if isinstance(got, str):
            return {"error": got}
        decisions[record_id].append(got[0])

    title_ids = {r.record_id for r in titled}
    added = []
    for record in todo:
        ds = decisions[record.record_id]
        last = ds[-1]
        unread = record.record_id in title_ids
        added.append(
            Screening(
                protocol_version=protocol.version,
                record_id=record.record_id,
                decisions=ds,
                title_only=unread,
                include=last.include and not unread,
                reason=ExclusionReason.no_abstract if unread and last.include else last.reason,
            )
        )
    # A new screening of a record replaces the one made against an older protocol version; the
    # older one stays in the workspace history.
    renewed = {s.record_id for s in added}
    everything = [*(s for s in screened if s.record_id not in renewed), *added]
    kappa = _kappa_of(everything)
    stored = [s.model_dump(mode="json") for s in everything]
    ws.put("screening", stored, Actor.agent)
    ws.put("kappa", kappa, Actor.agent)
    log, records_raw = ws.get("search_log") or [], ws.get("records") or []
    ws.put("prisma", build_prisma(log, records_raw, stored).model_dump(mode="json"), Actor.agent)
    return {
        "screened": len(added),
        "included": sum(s.include for s in added),
        "excluded": sum(not s.include for s in added),
        "abstracts_found_by_doi": len(found),
        "title_only": len(titled),
        "third_screener": sum(1 for s in added if len(s.decisions) == 3),
        "kappa": kappa,
        "kappa_target": target,
        "dual_screened_all": escalated or len(records) <= limit,
    }


def screening_tools(literature: Callable[[Any], LiteraturePort]) -> list[HarnessTool]:
    async def run(ctx: Any, args: ScreenArgs) -> dict[str, Any]:
        return await _screen(ctx, args, literature)

    screen = Tool(
        "screen",
        "Screen records against the locked protocol's eligibility criteria. record_ids lists "
        "the records to screen; empty means every record not yet screened against the current "
        "protocol's eligibility criteria (after an amendment of the criteria, all of them).",
        ScreenArgs,
        run,
    )
    return [HarnessTool(screen, SCREEN.name)]


def screen_call(ws: Workspace) -> tuple[str, ScreenArgs] | None:
    """The screening of every record not yet screened against the criteria of the locked protocol:
    the call the tool makes with no record ids."""
    raw = ws.get("protocol")
    if raw is None:
        return None
    protocol = Protocol.model_validate(raw)
    if not protocol.locked:
        return None
    valid = valid_versions(ws, protocol)
    done = {s["record_id"] for s in ws.get("screening") or [] if s["protocol_version"] in valid}
    todo = [r for r in ws.get("records") or [] if r["record_id"] not in done]
    return ("screen", ScreenArgs()) if todo else None


def check_screening(ws: Workspace) -> CheckResult:
    records = [Record.model_validate(r) for r in ws.get("records") or []]
    screenings = [Screening.model_validate(s) for s in ws.get("screening") or []]
    by_id = {s.record_id: s for s in screenings}
    missing = [r.record_id for r in records if r.record_id not in by_id]
    if missing:
        return CheckResult(False, f"these records have no screening: {', '.join(missing)}")
    raw = ws.get("protocol")
    if raw is not None:
        protocol = Protocol.model_validate(raw)
        if not protocol.locked:
            return CheckResult(False, "the protocol was amended; lock it and screen again")
        valid = valid_versions(ws, protocol)
        old = [s.record_id for s in screenings if s.protocol_version not in valid]
        if old:
            return CheckResult(
                False,
                f"{len(old)} records were screened against older eligibility criteria; screen "
                f"them again against version {protocol.version}",
            )
    unreasoned = [s.record_id for s in screenings if not s.include and s.reason is None]
    if unreasoned:
        return CheckResult(False, f"these excluded records have no reason: {', '.join(unreasoned)}")
    read = [s for s in screenings if not s.title_only and s.reason is not ExclusionReason.retracted]
    single = [s.record_id for s in read if len(s.decisions) < 2]
    limit = ws.get("screening_dual_limit") or 0
    if len(records) <= limit:
        if single:
            return CheckResult(
                False,
                f"the review has {len(records)} records, at most {limit}, so every record with an "
                f"abstract needs two screeners; these have one: {', '.join(single)}",
            )
    elif len(read) - len(single) < math.ceil(len(read) / DUAL_EVERY):
        return CheckResult(
            False,
            f"{len(read) - len(single)} of {len(read)} records with an abstract have two "
            "screeners; at least a fifth of them need two",
        )
    if "kappa" not in ws.names():
        return CheckResult(False, "the agreement between the screeners (kappa) is not computed")
    if ws.get("kappa") is None and _kappa_of(screenings) is not None:
        return CheckResult(False, "kappa is empty although at least two records have two decisions")
    return CheckResult(True)


def agreement_restrictions(ws: Workspace) -> list[str]:
    """What the screening leaves open, in words written by code: the agreement of the two
    screeners with its 2x2 counts and target, and the records read on a title alone."""
    screenings = [Screening.model_validate(s) for s in ws.get("screening") or []]
    lines: list[str] = []
    read = [s for s in screenings if not s.title_only]
    pairs = _pairs([s.decisions for s in read])
    if read and not pairs:
        lines.append("Screening agreement: no record was screened by two screeners.")
    elif pairs:
        both_yes = sum(1 for a, b in pairs if a and b)
        only_first = sum(1 for a, b in pairs if a and not b)
        only_second = sum(1 for a, b in pairs if b and not a)
        both_no = len(pairs) - both_yes - only_first - only_second
        kappa = cohen_kappa(pairs)
        target = ws.get("screening_kappa_target")
        line = (
            f"Screening agreement: {len(pairs)} of {len(read)} records with an abstract had two "
            f"independent screeners (both included {both_yes}; only the first included "
            f"{only_first}; only the second included {only_second}; both excluded {both_no}); "
            "Cohen's kappa "
        )
        line += "is not defined for these counts" if kappa is None else f"{kappa:.2f}"
        if target is not None:
            line += f", target {target:.2f}"
            if kappa is not None and kappa < target:
                line += ", below the target"
        lines.append(line + ".")
    unread = [s.record_id for s in screenings if s.title_only]
    if unread:
        titles = {r["record_id"]: r["title"] for r in ws.get("records") or []}
        lines.append(
            f"No source gave an abstract for {len(unread)} records, so they were read on their "
            "title alone, none was included and none counts toward the screened records: "
            + "; ".join(titles.get(i, i) for i in unread)
            + "."
        )
    return lines
