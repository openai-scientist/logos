"""Which decisions of the assistant wait for the researcher, and the preview of one that does.

The assistant fills the plan in by itself and the researcher approves it whole at the lock. A
decision waits for them only when it would make the plan answer another question than the one they
chose."""

import json
from contextlib import suppress
from dataclasses import replace

from logos_agent import Refused, Result
from logos_design.brief import label, shown
from logos_design.critique import text_hash
from logos_design.model import Decisions
from logos_design.parts import as_asked, received
from logos_design.problems import DesignError, blocking
from logos_design.steps import steps
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import func, select

from management.workspace.design import service
from management.workspace.models import StudyRecord
from management.workspace.record import CAUSATION

#: the fields that say what question the plan answers, with the item of ``received`` that compares
#: each with what the question stage asked (None: code does not compare it)
MEANING = {
    "level": "rows",
    "outcome": "outcome",
    "population": "population",
    "sesoi": "size",
    "exposure": "contrast",
    "groups": "contrast",
    "intercurrent": None,
}


def changed(design, values):
    """Apply a validated partial decision without changing the saved draft."""
    base = design.decisions.model_dump() if design.decisions else {"level": "exploration"}
    # one of the two says what is compared: the one given now takes the place of the other
    for given, other in (("groups", "exposure"), ("exposure", "groups")):
        if values.get(given) and not values.get(other):
            base = {k: v for k, v in base.items() if k != other}
    try:
        made = Decisions.model_validate({**base, **values})
    except ValidationError as error:
        wrong = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:5])
        shapes = "; ".join(f"{f} takes {_shape(f)}" for f in values if f in Decisions.model_fields)
        raise Refused(f"Invalid decision: {wrong}. {shapes}") from error
    made, asked = as_asked(design.question, made), []
    if values.get("groups") and made.groups is not None:
        asked += [("groups", f) for f in (*made.groups.a, *made.groups.b)]
    if values.get("rival_checks"):
        asked += [("rival_checks", c.filter) for c in made.rival_checks if c.filter is not None]
    for field, f in asked:
        if wrong := f.misfit():
            raise Refused(f"Invalid decision: {field}: {f.column}: {wrong}")
    return replace(design, decisions=made)


#: a choice made for one outcome, which another outcome does not take over
_OF_THE_OUTCOME = {"sesoi", "sesoi_basis", "sesoi_source", "missing_mechanism", "missing_reason"}


def carried(design, values):
    """``values`` on a plan whose question changed, with each choice they do not name as it was:
    one card confirms all of them, and approving it emptied what the assistant had not repeated
    (the person's 250 dollars and the groups they compare, 27 December). What the newer question
    itself says stays, and a choice that no longer fits it is left open."""
    opened, now = design.opened_again, design.decisions
    if not opened or now is None:
        return changed(design, values)
    another = (opened.get("outcome") or {}).get("was") != now.outcome
    was = {
        f: x["was"] for f, x in opened.items()
        if f in Decisions.model_fields and f not in values
        and (f == "level" or getattr(now, f) in (None, [], {}, False))
        and not (another and f in _OF_THE_OUTCOME)
        and not (f in ("groups", "exposure") and (now.groups or now.exposure))
    }  # fmt: skip
    if was.get("own_methods"):  # one that reads a column forbidden since does not come back
        leaking = design.data.leaking()
        was["own_methods"] = [
            m for m in was["own_methods"] if not leaking.intersection(m.get("columns") or [])
        ]
    try:
        return changed(design, {**was, **values})
    except Refused:
        after = changed(design, values)
        for f, value in was.items():
            with suppress(Refused):
                after = changed(after, {f: value})
        return after


def _shape(field: str) -> str:
    """The JSON shape a decision's field takes, so one refusal is enough to give it right."""
    made = TypeAdapter(Decisions.model_fields[field].annotation).json_schema()
    held = made.pop("$defs", {})

    def said(s: dict) -> object:
        if "$ref" in s:
            return said(held[s["$ref"].rsplit("/", 1)[1]])
        if "enum" in s:
            return "|".join(map(str, s["enum"]))
        if "anyOf" in s:
            return " or ".join(str(said(x)) for x in s["anyOf"] if x.get("type") != "null")
        if s.get("type") == "array":
            return [said(s.get("items", {}))]
        if "properties" in s:
            need = s.get("required", [])
            return {k + ("" if k in need else "?"): said(v) for k, v in s["properties"].items()}
        return s.get("const") or s.get("type", "any")

    return json.dumps(said(made), ensure_ascii=False)


def meant(decisions, field: str):
    """What a field says of the question: an event and how it is handled. The note on it counts
    only where it holds the rule itself (what the event is counted as, or what is imagined)."""
    value = getattr(decisions, field, None)
    if field != "intercurrent":
        return value
    ruled = ("composite", "hypothetical")
    return [(x.event, x.strategy, x.note if x.strategy in ruled else "") for x in value or []]


def asks_another(before, after) -> bool:
    """Whether the decisions of ``after`` make the plan answer another question than ``before``
    did: a new difference from what the question stage asked, or a field of ``MEANING`` moved off
    a value it held. Going back to what was asked is no such change. With no copy of what was
    asked there is nothing to compare with, so any change of those fields counts."""
    if before.opened_again:
        return True  # made for the question before: the person confirms them all on one card
    question = before.question

    def read(design):
        if design.decisions is None:
            return []
        return received(question, design.decisions, [], level_asked=design.level_asked)

    now = read(after)
    changed = {(r.kind, r.asked, r.plan) for r in now if r.state == "changed"}
    if changed - {(r.kind, r.asked, r.plan) for r in read(before) if r.state == "changed"}:
        return True
    # one only stated was not compared: moving it still counts
    as_asked = {r.kind for r in now if r.state == "kept"}
    compared = bool((question.hypothesis or {}).get("asked"))
    for field, kind in MEANING.items():
        was = meant(before.decisions, field)
        if meant(after.decisions, field) == was or kind in as_asked:
            continue
        if was or not compared:
            return True
    return False


#: the field of the plan each item of ``received`` is set by, where one field sets it
_FIELD = {kind: field for field, kind in MEANING.items() if kind} | {
    "comparison": "groups", "claim": "the kind of answer", "direction": "the side it predicts",
    "rival": "an explanation to rule out", "confounder": "a column held equal",
    "answered_when": "when the question is answered", "baseline": "the baseline compared with",
}  # fmt: skip


def card(before, after, why: str) -> dict:
    """What the researcher decides on, once, with one tap: each thing that changes from what they
    asked, why, and what each answer does. The assistant proposes it, so approving is what it
    recommends. ``before`` is ``after`` when the change already stands in the draft."""

    def read(design):
        d = design.decisions
        if before is after:  # as the open point of the review reads it
            p = service.filled(design).protocol
            found = received(p.question, d, p.rivals, p.level)
        else:
            found = received(before.question, d, [], level_asked=after.level_asked) if d else []
        return [r for r in found if r.state == "changed"]

    anew = before.opened_again if before is not after else {}
    had = [] if before is after else [(r.kind, r.asked, r.plan) for r in read(before)]
    changes = _again(anew, after) if anew else []
    changes += [
        {"what": label(_FIELD.get(r.kind, r.kind)), "from": r.asked, "to": r.plan or "nothing"}
        for r in read(after)
        if (r.kind, r.asked, r.plan) not in had and _FIELD.get(r.kind) not in anew
    ]
    said = {c["what"] for c in changes}
    for field in MEANING:
        was, now = meant(before.decisions, field), meant(after.decisions, field)
        if was != now and label(field) not in said:
            protocol = service.filled(after).protocol
            changes.append({
                "what": label(field),
                "from": shown(protocol, field, getattr(before.decisions, field, None)),
                "to": shown(protocol, field, getattr(after.decisions, field, None)),
            })  # fmt: skip
    held = service.filled(after) if after.decisions.level == "confirmation" else None
    out_of_reach = held is not None and held.protocol.level != "confirmation"
    for c in changes:
        if out_of_reach and c["what"] == label("level"):
            seal = after.data.sealed
            none = seal is None or not seal.rows
            c["to"] = shown(held.protocol, "level", held.protocol.level) + (
                ". No unseen rows exist: none were kept aside, so these data cannot confirm it"
                if none
                else ". These data cannot confirm it: " + " ".join(held.protocol.ceiling.reasons)
            )
    return {
        "title": "The question changed: confirm the choices of the plan"
        if anew
        else "Change what the plan answers: " + ", ".join(c["what"] for c in changes),
        "changes": changes,
        "why": why.strip(),
        "recommended": "decline" if out_of_reach else "approve",
        "approve": "The plan records that you want a confirmation and stays a first answer until "
        "there are unseen rows."
        if out_of_reach
        else "The plan goes on with these choices, as yours."
        if anew
        else "The plan goes on with this change, and the report says it was made and why.",
        "decline": "They stay open: say which you want another way."
        if anew
        else "The plan keeps what you asked. The assistant does not ask this again unless "
        "you bring it up.",
        "key": int(text_hash(json.dumps([before.object_id, changes], default=str))[:12], 16),
    }


def _was(protocol, opened: dict) -> dict[str, str]:
    """Each choice of ``opened`` in words."""
    fields = {f: x["was"] for f, x in opened.items() if f in Decisions.model_fields}
    old = Decisions.model_validate({"level": "exploration", **fields})
    told = {f: shown(protocol, f, getattr(old, f)) for f in fields}
    if "deviation" in opened:
        told["deviation"] = "; ".join(str(d.get("reason")) for d in opened["deviation"]["was"])
    return {f: told.get(f) or str(x["was"]) for f, x in opened.items()}


def said_again(protocol, opened: dict) -> str:
    """The choices made for the question before, each as it was and who had made it."""
    told = _was(protocol, opened).items()
    return "; ".join(f"{label(f)}: {was} ({opened[f]['by']})" for f, was in told)


def _again(opened: dict, after) -> list[dict]:
    protocol = service.filled(after).protocol
    now = _was(protocol, service.choices_of(replace(after, opened_again={})))
    if protocol.family:  # read together by the standard until the person says otherwise
        now.setdefault("family", protocol.family.combine)
    return [
        {"what": label(f), "from": f"{was} ({opened[f]['by']})", "to": now.get(f, "none")}
        for f, was in _was(protocol, opened).items()
    ]


def card_words(made: dict) -> list[str]:
    """Its strings are the plan's own words, never a row of the data."""
    told = [v for v in made.values() if isinstance(v, str)]
    return [*made, *told, *(x for c in made["changes"] for x in (*c, *map(str, c.values())))]


def declined_text(made: dict, opened: bool = False) -> str:
    if opened:
        return (
            "The researcher did not confirm these choices: ask which they want another way, then "
            "propose them all again."
        )
    kept = "; ".join(f"{c['what']}: {c['from']}" for c in made["changes"])
    return (
        f"The researcher declined this change: put back what they asked ({kept}). It is asked "
        "again only after the question changes or they bring it up: where something new speaks "
        "for it, ask them first with ask_researcher."
    )


async def declined(db, workspace_id, made: dict) -> bool:
    """Whether the researcher declined this very change and nothing reopened it since: a newer
    question under the plan, or their own word. They answer cards and write no messages, so an
    answer to a question is their word too: counting messages alone made a no last for ever."""
    rows = await db.execute(
        select(StudyRecord.kind, StudyRecord.payload)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_(("approval.requested", "approval.decided", "turn.started",
                                  "user.message.delivered", "ask.resolved",
                                  "design.refreshed")),
        )
        .order_by(StudyRecord.seq)
    )  # fmt: skip
    asked, no = set(), False
    for kind, body in rows:
        if kind == "approval.requested":
            if ((body.get("preview") or {}).get("card") or {}).get("key") == made["key"]:
                asked.add(body["call_id"])
        elif kind == "approval.decided":
            if body.get("call_id") in asked:
                no = body.get("decision") == "rejected"
        elif body.get("role") != "tutor" and (
            kind in ("user.message.delivered", "design.refreshed")
            or body.get("said" if kind == "turn.started" else "answer")
        ):
            no = False
    return no


async def approval(db, context):
    """The approval request this call answered, None when it ran without asking for one (a pause
    for the budget asks to go on spending, and nothing about the plan)."""
    started = await db.get(StudyRecord, CAUSATION.get()) if CAUSATION.get() else None
    if started is None:
        return None
    return await db.scalar(
        select(StudyRecord.payload)
        .where(
            StudyRecord.workspace_id == context.workspace_id,
            StudyRecord.kind == "approval.requested",
            StudyRecord.payload["session_id"].as_string() == str(context.session_id),
            StudyRecord.payload["turn_id"].as_string() == started.payload["turn_id"],
            StudyRecord.payload["call_id"].as_string() == started.payload["call_id"],
            func.coalesce(StudyRecord.payload["reason"].as_string(), "approval") != "budget",
        )
        .order_by(StudyRecord.seq.desc())
        .limit(1)
    )


async def approver(db, context, before, after, why: str = "") -> str | None:
    """Who approved the change: the researcher when this call waited for them, None when the
    assistant made it alone. One that had to wait and did not is refused."""
    if await approval(db, context) is not None:
        return str(context.user_id)
    if asks_another(before, after):
        if await declined(db, context.workspace_id, made := card(before, after, why)):
            raise Refused(declined_text(made, bool(before.opened_again)))
        raise Refused(
            "The design changed since the card: call the tool again, its new card shows the plan "
            "as it is now."
        )
    return None


def compare(before, after):
    """Read the proposed impact through the same fill and blockers as the design screen."""

    def state(design):
        try:
            made = service.filled(design)
        except DesignError as error:
            raise Refused(error.message) from error
        protocol = made.protocol if made else None
        problems = made.problems if made else []
        blockers = blocking(problems)
        return (
            {(p.code, p.field, p.message) for p in blockers},
            {row["step"]: row["state"] for row in steps(design.status, protocol, problems, False)},
            {
                "power_at_sesoi": protocol.diagnosis.power_at_sesoi
                if protocol and protocol.diagnosis else None,
                "configurations": len(protocol.matrix) if protocol else 0,
                "estimated_seconds": protocol.dry_run.estimate_seconds
                if protocol and protocol.dry_run else None,
            },
        )  # fmt: skip

    old, old_steps, old_numbers = state(before)
    new, new_steps, new_numbers = state(after)
    forbidden = [msg for code, _, msg in new - old if code == "COLUMN_FORBIDDEN"]
    if forbidden:
        raise Refused(" ".join(sorted(forbidden)))

    def describe(blockers):
        return [{"code": c, "field": f, "message": m} for c, f, m in sorted(blockers)]

    data = {
        "impact_preview": {
            "blocking_added": describe(new - old),
            "blocking_removed": describe(old - new),
            "steps_changed": [
                {"step": key, "before": old_steps.get(key), "after": status}
                for key, status in new_steps.items() if old_steps.get(key) != status
            ],
            "before": old_numbers,
            "after": new_numbers,
        },
    }  # fmt: skip
    words = [p["message"] for p in describe(old | new)]
    words += [p["field"] for p in describe(old | new)]
    words += [p["code"] for p in describe(old | new)]
    words += [*old_steps, *new_steps, *old_steps.values(), *new_steps.values()]
    return Result(data, words=words)
