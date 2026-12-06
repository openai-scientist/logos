"""The researcher's checks of the review, each asked inside a round where its answer changes what
follows:

- after the screening of a round, the records whose decision is least settled: those the two
  screeners disagreed on (a third settled them) and, on the first check, a pilot sample of kept
  and left-out records, the least sure first. Cochrane's MECIR standards ask that the criteria be
  piloted and that disagreements be resolved by a set process (C39);
- after the cards of a round are read, each new card's findings beside the quotes they rest on.
  MECIR asks that a second person check the data extracted on outcomes (C45, C46);
- once the evidence map holds a downgrade of a cell's certainty the researcher has not seen, each
  such downgrade. GRADE asks that the judgement of each domain be stated and open to challenge.

Each check is one question whose rows go with it as data; the researcher marks rows and the
answer's params carry their ids. Code applies them: a marked record takes the researcher's
decision (stored last in its screening, screener ``user``, counted apart in the PRISMA flow); a
marked card is set aside (read by no cell and cited by no hypothesis or brief, kept in the
literature base with the note); a marked downgrade is lifted with the note, which it needs. With an
away researcher, an answer that is not theirs, nothing marked or the setting off, nothing changes
and the screeners', the extractor's and code's results stand. Every check put is recorded in the
workspace object ``CHECKS``, so a rerun does not ask it twice.
"""

from __future__ import annotations

from typing import Any

from logos_contract.actions import Presence
from logos_engine.context import Answer, AskOption, RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.permissions import policy_for

from logos_hypothesis import live_events
from logos_hypothesis.evidence.evidence_map import CHECKS, downgrade_domain
from logos_hypothesis.evidence.models import (
    Card,
    ExclusionReason,
    Record,
    Screening,
    ScreeningDecision,
    overruled,
)
from logos_hypothesis.evidence.search import build_prisma

AGREE, CHANGE = "agree", "change"
#: The most rows one check shows; the least settled come first.
MAX_ROWS = 30
#: The longest quote a row carries.
_QUOTE = 400


def _checks(ws: Workspace) -> dict[str, Any]:
    return dict(ws.get(CHECKS) or {})


def _save(ws: Workspace, checks: dict[str, Any]) -> None:
    ws.put(CHECKS, checks, Actor.code)


def _can_ask(ctx: RunContext) -> bool:
    if not getattr(ctx.settings, "researcher_checks", True):
        return False
    request = getattr(ctx, "request", None)
    return request is None or policy_for(request).presence is not Presence.away


def _marked(answer: Answer, key: str, allowed: set[str]) -> list[str]:
    """The ids the researcher marked, in the order shown, when the answer is theirs and asks for
    a change; an id the check did not show is ignored."""
    if answer.by != "researcher" or answer.option_id != CHANGE:
        return []
    given = answer.params.get(key)
    ids = [str(i) for i in given] if isinstance(given, list) else []
    return [i for i in dict.fromkeys(ids) if i in allowed]


def _options(change: str, change_detail: str, agree: str, agree_detail: str) -> list[AskOption]:
    return [
        AskOption(id=AGREE, label=agree, description=agree_detail),
        AskOption(id=CHANGE, label=change, description=change_detail),
    ]


# -- the screening ----------------------------------------------------------------------------


def screening_rows(ws: Workspace, new_ids: list[str], pilot_each: int) -> list[dict[str, Any]]:
    """The rows of a screening check over the records ``new_ids`` screened in this round: each
    disagreement the third screener settled, then, on the first check, the least sure kept and
    left-out records up to ``pilot_each`` of each. A record read on its title alone, a retracted
    one and one the researcher already decided are never shown."""
    first_check = not _checks(ws).get("screening")
    records = {r["record_id"]: Record.model_validate(r) for r in ws.get("records") or []}
    stored = {s["record_id"]: Screening.model_validate(s) for s in ws.get("screening") or []}
    shown = [
        stored[i]
        for i in dict.fromkeys(new_ids)
        if i in stored
        and i in records
        and not stored[i].title_only
        and stored[i].reason is not ExclusionReason.retracted
        and stored[i].decisions[-1].screener != "user"
    ]
    picked: dict[str, str] = {}
    for s in shown:
        if any(d.screener == "third" for d in s.decisions):
            picked[s.record_id] = "disagreement"
    if first_check and pilot_each:
        for include in (True, False):
            side = sorted(
                (s for s in shown if s.include is include and s.record_id not in picked),
                key=lambda s: s.decisions[-1].score,
            )
            for s in side[:pilot_each]:
                picked[s.record_id] = "pilot"
    rows = []
    for record_id, why in list(picked.items())[:MAX_ROWS]:
        s, record = stored[record_id], records[record_id]
        last = s.decisions[-1]
        rows.append(
            {
                "id": record_id,
                "title": record.title,
                "citation": live_events.citation(record),
                "year": record.year or None,
                "abstract": record.abstract[:1200],
                "kept": s.include,
                "reason": "" if s.include else (s.reason.value if s.reason else ""),
                "purpose": last.purpose,
                "sure": round(last.score, 2),
                "why": why,
                "screeners": [
                    {
                        "who": d.screener,
                        "kept": d.include,
                        "reason": d.reason.value if d.reason else "",
                    }
                    for d in s.decisions
                ],
            }
        )
    return rows


def _flip(ws: Workspace, ids: list[str], note: str, answer: Answer) -> list[Screening]:
    """Give each marked record the researcher's decision, the opposite of the screeners' one."""
    raw = ws.get("screening") or []
    changed: list[Screening] = []
    stored = []
    for entry in raw:
        s = Screening.model_validate(entry)
        if s.record_id in ids:
            leave = s.include
            other = next(
                (d.reason for d in reversed(s.decisions) if not d.include and d.reason), None
            )
            decision = ScreeningDecision(
                record_id=s.record_id,
                screener="user",
                include=not leave,
                score=1.0,
                reason=(other or ExclusionReason.researcher) if leave else None,
                purpose="" if leave else f"kept by the researcher{f': {note}' if note else ''}",
            )
            s = overruled(s, decision)
            changed.append(s)
        stored.append(s.model_dump(mode="json"))
    if changed:
        ws.put("screening", stored, Actor.user, answer=answer)
        ws.put(
            "prisma",
            build_prisma(
                ws.get("search_log") or [],
                ws.get("records") or [],
                stored,
                ws.get("not_screened") or [],
            ).model_dump(mode="json"),
            Actor.code,
        )
    return changed


async def screening_check(ctx: RunContext, ws: Workspace, new_ids: list[str]) -> dict[str, Any]:
    """Ask the researcher about the least settled screening decisions of the round and apply what
    they change. The result says what the round passes on to the agent; empty when nothing was
    asked."""
    if not _can_ask(ctx):
        return {}
    pilot = int(getattr(ctx.settings, "screening_pilot_each", 5))
    rows = screening_rows(ws, new_ids, pilot)
    if not rows:
        return {}
    disagreements = sum(r["why"] == "disagreement" for r in rows)
    pilot_rows = len(rows) - disagreements
    parts = []
    if disagreements:
        parts.append(f"{disagreements} the two screeners disagreed on")
    if pilot_rows:
        parts.append(f"{pilot_rows} the screener was least sure of, kept and left out")
    question = (
        "Check these screening decisions: "
        + " and ".join(parts)
        + ". Mark each paper whose decision you would reverse; the rest stand."
    )
    answer = await ctx.ask_async(
        question,
        _options(
            "Reverse the papers I marked",
            "Each marked paper is kept or left out as you say, recorded as your decision.",
            "The decisions stand",
            "The screeners' decisions are used as they are.",
        ),
        AGREE,
        "The criteria are yours. A check of the decisions the screeners found hardest shows "
        "whether the criteria are applied as you meant them before the papers are read.",
        counted=False,
        sealed=True,
        header="Screening",
        data={"check": "screening", "key": "reversed", "rows": rows},
        action="check_screening",
    )
    note = answer.text.strip() if answer.by == "researcher" else ""
    ids = _marked(answer, "reversed", {r["id"] for r in rows})
    changed = _flip(ws, ids, note, answer)
    records = {r["record_id"]: Record.model_validate(r) for r in ws.get("records") or []}
    for s in changed:
        live_events.emit_screen_batch(
            ctx, [records[s.record_id]], {s.record_id: s.decisions}, set()
        )
    checks = _checks(ws)
    checks["screening"] = [
        *(checks.get("screening") or []),
        {
            "shown": [r["id"] for r in rows],
            "reversed": ids,
            "by": answer.by,
            "note": note,
        },
    ]
    _save(ws, checks)
    live_events.emit_screen_flow(ctx, ws)
    kept = [s.record_id for s in changed if s.include]
    told: dict[str, Any] = {"shown": len(rows), "reversed": len(ids)}
    if kept:
        told["kept_by_researcher"] = kept
        told["next"] = (
            "the researcher kept these records against the screeners: read them with extract or "
            "deep in this or the next round"
        )
    if left := [s.record_id for s in changed if not s.include]:
        told["left_out_by_researcher"] = left
    if note:
        told["note"] = note
    return told


# -- the findings -----------------------------------------------------------------------------

#: What a descriptive result says in place of a direction.
DESCRIPTIVE_SAID = "a level reported, no relation"


def _finding(effect: Any) -> str:
    exposure = (effect.exposure_text or effect.exposure).replace("_", " ")
    outcome = (effect.outcome_text or effect.outcome).replace("_", " ")
    value = (
        f" ({effect.measure} {effect.value}{f' {effect.unit}' if effect.unit else ''})"
        if effect.value is not None
        else ""
    )
    # a descriptive result is a level in one group: it relates nothing, so it has no direction to
    # check, and the evidence map counts none for it
    said = DESCRIPTIVE_SAID if effect.kind == "descriptive" else effect.direction
    return f"{exposure} → {outcome}: {said}{value}"


def findings_rows(ws: Workspace, card_ids: list[str]) -> list[dict[str, Any]]:
    """One row per card of ``card_ids`` that holds a finding and was not shown before: its
    findings, each with the quote it rests on."""
    checks = _checks(ws)
    asked = set(checks.get("findings_asked") or [])
    records = {r["record_id"]: Record.model_validate(r) for r in ws.get("records") or []}
    cards = {c["card_id"]: Card.model_validate(c) for c in ws.get("cards") or []}
    rows = []
    for card_id in dict.fromkeys(card_ids):
        card = cards.get(card_id)
        if card is None or not card.effects or card_id in asked:
            continue
        record = records.get(card.record_id)
        rows.append(
            {
                "id": card_id,
                "title": record.title if record else "",
                "citation": live_events.citation(record) if record else card.record_id,
                "scope": card.scope,
                # two effects read the same way from the same words are one finding to check
                "findings": [
                    {"text": text, "quote": quote}
                    for text, quote in dict.fromkeys(
                        (_finding(e), e.quote[:_QUOTE]) for e in card.effects
                    )
                ][:6],
            }
        )
    return rows[:MAX_ROWS]


async def findings_check(ctx: RunContext, ws: Workspace, card_ids: list[str]) -> dict[str, Any]:
    """Ask the researcher to check the findings of the round's new cards against their quotes and
    set aside the cards they mark."""
    if not _can_ask(ctx):
        return {}
    rows = findings_rows(ws, card_ids)
    if not rows:
        return {}
    answer = await ctx.ask_async(
        f"Check the findings read from {len(rows)} papers against the quotes they rest on. Mark "
        "each paper whose findings do not say what its quote says; the rest are used.",
        _options(
            "Set aside the papers I marked",
            "A marked paper's findings go into no cell of the evidence map and no hypothesis "
            "may cite it. Say why in your note.",
            "The findings match",
            "Every finding is used as it was read.",
        ),
        AGREE,
        "The evidence map and the hypotheses are built from these findings. A person checking "
        "what was read from each paper catches a direction or a number taken the wrong way.",
        counted=False,
        sealed=True,
        header="Findings",
        data={"check": "findings", "key": "set_aside", "rows": rows},
        action="check_findings",
    )
    note = answer.text.strip() if answer.by == "researcher" else ""
    ids = _marked(answer, "set_aside", {r["id"] for r in rows})
    checks = _checks(ws)
    aside = dict(checks.get("set_aside") or {})
    for card_id in ids:
        aside[card_id] = note or "the researcher said the findings do not match the paper"
    checks["set_aside"] = aside
    checks["findings_asked"] = [*(checks.get("findings_asked") or []), *(r["id"] for r in rows)]
    if answer.by == "researcher":
        confirmed = [r["id"] for r in rows if r["id"] not in ids]
        checks["confirmed"] = [*(checks.get("confirmed") or []), *confirmed]
    _save(ws, checks)
    if answer.by == "researcher":
        records = {r["record_id"]: r for r in ws.get("records") or []}
        cards = {c["card_id"]: Card.model_validate(c) for c in ws.get("cards") or []}
        for row in rows:
            card = cards[row["id"]]
            set_aside = row["id"] in ids
            live_events.emit_card_extracted(
                ctx,
                card,
                Record.model_validate(records[card.record_id])
                if card.record_id in records
                else {"record_id": card.record_id},
                "set_aside" if set_aside else "confirmed",
                aside.get(row["id"], "") if set_aside else "",
            )
    told: dict[str, Any] = {"shown": len(rows)}
    if ids:
        told["set_aside_by_researcher"] = ids
        told["next"] = (
            "the researcher set aside the findings of these cards: they are in no cell, and no "
            "hypothesis or brief may cite them"
        )
    return told


# -- the certainty ----------------------------------------------------------------------------


def certainty_rows(ws: Workspace) -> list[dict[str, Any]]:
    """One row per downgrade of a cell's certainty the researcher has not been shown."""
    checks = _checks(ws)
    asked = set(checks.get("certainty_asked") or [])
    protocol = ws.get("protocol") or {}
    rows = []
    for cell in (ws.get("evidence_map") or {}).get("cells") or []:
        key = f"{cell['exposure']} x {cell['outcome']}"
        for reason in cell.get("certainty_reasons") or []:
            row_id = f"{key}|{downgrade_domain(reason)}"
            if row_id in asked:
                continue
            rows.append(
                {
                    "id": row_id,
                    "cell": key,
                    "exposure": live_events.concept_label(protocol, "exposures", cell["exposure"]),
                    "outcome": live_events.concept_label(protocol, "outcomes", cell["outcome"]),
                    "certainty": cell.get("certainty"),
                    "studies": cell.get("study_count", 0),
                    "domain": downgrade_domain(reason),
                    "reason": reason,
                }
            )
    return rows[:MAX_ROWS]


async def certainty_check(ctx: RunContext, ws: Workspace) -> dict[str, Any]:
    """Ask the researcher about each new downgrade of a cell's certainty and lift the ones they
    mark, with their note as the reason. The map is rebuilt by its next build; the result tells the
    agent so."""
    if not _can_ask(ctx):
        return {}
    rows = certainty_rows(ws)
    if not rows:
        return {}
    answer = await ctx.ask_async(
        f"The certainty of the evidence was lowered {len(rows)} "
        f"{'time' if len(rows) == 1 else 'times'}. Mark a reason you judge "
        "not serious for this question and say why in your note; the rest stand.",
        _options(
            "Lift the reasons I marked",
            "Each marked reason no longer lowers the certainty; your note is kept as the reason.",
            "The ratings stand",
            "The certainty stays as code rated it.",
        ),
        AGREE,
        "How sure the field is decides which gaps are worth testing. Each reason for lowering it "
        "is a judgement you may challenge, as long as you say why.",
        counted=False,
        sealed=True,
        header="Certainty",
        data={"check": "certainty", "key": "lifted", "rows": rows, "note_needed": True},
        action="check_certainty",
    )
    note = answer.text.strip() if answer.by == "researcher" else ""
    ids = _marked(answer, "lifted", {r["id"] for r in rows})
    checks = _checks(ws)
    checks["certainty_asked"] = [*(checks.get("certainty_asked") or []), *(r["id"] for r in rows)]
    told: dict[str, Any] = {"shown": len(rows)}
    if ids and not note:
        # a lifted downgrade needs the researcher's reason; without one the rating stands
        told["not_lifted"] = "the researcher marked reasons but gave no note, so none is lifted"
        ids = []
    lifted = {cell: dict(domains) for cell, domains in (checks.get("lifted") or {}).items()}
    for row_id in ids:
        cell, _, domain = row_id.partition("|")
        lifted.setdefault(cell, {})[domain] = note
    checks["lifted"] = lifted
    _save(ws, checks)
    if ids:
        told["lifted_by_researcher"] = ids
        told["next"] = "call build_map: the researcher lifted these downgrades with a reason"
    return told
