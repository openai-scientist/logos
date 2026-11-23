"""lock_plan: pin the plan, its programs and golden outputs. Only the researcher locks."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, answer_text, current_workspace
from logos_engine.harness import requests as asked
from logos_engine.harness.actions import APPROVE
from logos_engine.harness.loop import WORDS_LEFT
from logos_engine.i18n.catalog import NO_CHANGE, NOT_LOCKED
from pydantic import BaseModel, Field

from logos_experiment_design import covariates, items, ledger, programs
from logos_experiment_design.earlier import carried_lines
from logos_experiment_design.plan import assemble, current_diagnosis, label_reason, lock_for
from logos_experiment_design.tools import described, folded, mediated
from logos_experiment_design.tools.aside import set_aside_words
from logos_experiment_design.tools.common import first, refuse
from logos_experiment_design.tools.decision import margin_source_words
from logos_experiment_design.tools.own_question import considered_lines, own_question_lines
from logos_experiment_design.workbench import choices, outlook, risks
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workspace import (
    ALL_ROWS,
    diagnosis_alpha,
    hypotheses_of,
    limits_of,
    mapping,
    margin_said,
    put,
    split_kind,
    split_of,
)

LOCK_PLAN = "experiment_design.lock_plan"
#: The records of the plan at each ask of the lock question, by the number of asks before it.
LOCK_ASKS = "lock_asks"
#: Pinned: only the researcher reopens a lock (S4); the call runs once they approve it.
REOPEN = ActionType(name="experiment_design.reopen_lock", group=ActionGroup.pinned)
REOPEN_LOCK = REOPEN.name
#: The call runs only when the researcher approved it, so the approving actor is the researcher.
LOCKED_BY = "researcher"


class ReopenArgs(BaseModel):
    change: str = Field(
        min_length=1,
        max_length=600,
        description="What in the plan must change and why, in plain words; shown to the "
        "researcher, who decides whether to reopen the lock.",
    )


class LockArgs(BaseModel):
    explanation: str = Field(
        default="",
        max_length=600,
        description="Two or three plain sentences that read the design for the researcher, "
        "with no digits. Shown in the lock question under the plan, as your "
        "reading.",
    )


AGENT_CHOICES = (
    "What the agent chose in this design, each with its reason. These are not your answers: to "
    "change one, answer no and type which."
)
AGENT_READING = (
    "How the agent reads this design, in its own words. Code did not check these sentences; "
    "where they differ from the lines above, the lines above are the plan:"
)
#: The head of the gaps in the lock question: what the plan locks without, as limits.
GAPS_HEAD = "Not done before the lock; the plan locks with each as a limit the result states:"
TEACH_BACK_ASK = (
    "Before you approve, type one sentence in your own words that says what this design can tell "
    "and what it cannot. The lock records it with the plan."
)
TEACH_BACK_MISSING = (
    "the lock needs the researcher's teach-back sentence: ask them to type one sentence that "
    "says what the design can tell and what it cannot in the answer that approves lock_plan, "
    "then call lock_plan again"
)


def requests_open(ws: Workspace) -> str | None:
    """Why nothing locks while the researcher has an open request: what they objected to or asked
    for is answered before they lock (S4)."""
    if not (waiting := asked.open_of(ws)):
        return None
    return (
        f"nothing is locked: {len(waiting)} request(s) of the researcher are open "
        f"({', '.join(r['id'] for r in waiting)}). Close each with answer_request, done by a "
        "tool that changed the plan or declined with a reason they read, then call lock_plan "
        "again, which asks them again"
    )


def lock_refusal(ws: Workspace) -> str | None:
    """Why the plan cannot be locked yet: a hypothesis has no estimand, or no program the registry
    accepts with a golden output on the twin. Nothing else waits: every other missing part is a gap
    the plan states, and the researcher approves the lock with a teach-back sentence."""
    if ws.get("lock") is not None and items.check_lock(ws).ok:
        return "the plan is locked already"
    if refusal := requests_open(ws):
        return refusal
    if refusal := after_held(ws):
        return refusal
    if others := items.unmet(ws):
        return (
            "the lock needs an estimand of each hypothesis and a program with a golden output on "
            "the twin: " + first(others)
        )
    return None


def _owned(ws: Workspace, hid: str, column: str) -> bool:
    """Whether the researcher decided, with their reason, to keep adjusting for ``column``."""
    kept = ledger.mediated_answer(ws, hid, column)
    return kept is not None and kept.value == ledger.KEPT_ADJUSTING


def after_held(ws: Workspace) -> str | None:
    """Why the plan cannot lock on a set that adjusts for a column the researcher said came after
    the exposure: only their own answer, to keep adjusting for it with their reason, lets it stay.
    None when no such column is held."""
    for h in hypotheses_of(ws):
        hid = h["id"]
        held = [
            c
            for c in _covariates(ws, hid)
            if ledger.researcher_tier(ws, c) == "after" and not _owned(ws, hid, c)
        ]
        if held:
            return (
                f"{hid}: the plan adjusts for {', '.join(held)}, which you said the exposure "
                "could have changed, so adjusting for it would hide part of the effect: call "
                f"set_adjustment for {hid} again without it"
            )
    return None


def claim_words(key: str) -> str:
    """The exposure and the outcome of a claim key in plain words, without its direction."""
    parts = [p for p in re.split(r"\||->", key) if any(c.isalpha() for c in p)]
    return " and ".join(p.replace("+", " and ").replace("_", " ") for p in parts[:2])


def _runs(count: int) -> str:
    return f"{count} earlier run" + ("" if count == 1 else "s")


_SOURCE_SHOWN = 120


def _clip(text: str, limit: int) -> str:
    """The text cut at the last sentence end within ``limit``; else at a word, with dots."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)", text[: limit + 1])]
    if ends and ends[-1] >= limit // 3:
        return text[: ends[-1]]
    return text[: limit - 3].rstrip() + "..."


def _adjustment_words(dag: dict[str, Any] | None, covariates: list[str]) -> str:
    """What the estimate adjusts for: the adjustment set of a causal claim's diagram, else the
    covariates of the program."""
    if dag is None:
        return ", ".join(covariates) or "nothing"
    chosen = ", ".join(dag.get("adjustment_set") or []) or "nothing"
    left = dag.get("residual_confounders") or []
    barred = dag.get("barred_confounders") or []
    return (
        chosen
        + (f"; causes it cannot measure and does not block: {', '.join(left)}" if left else "")
        + (f"; measured causes code bars from adjustment: {', '.join(barred)}" if barred else "")
    )


def _covariates(ws: Workspace, hid: str) -> list[str]:
    return list((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])


def _split_words(ws: Workspace) -> str:
    split = split_of(ws)
    fractions, sizes = split.get("fractions") or {}, split.get("sizes") or {}
    if split_kind(ws) == ALL_ROWS:
        return (
            "no confirmation part, by your choice: every row is used, and every result is "
            "exploratory"
        )
    if not fractions:
        return "no split: all rows are used for the confirmatory test"
    parts = [
        f"{name} {round(share * 100)}%" + (f" ({sizes[name]} rows)" if name in sizes else "")
        for name, share in fractions.items()
    ]
    counted = "; the counts are of the rows with every question column filled" if sizes else ""
    return ", ".join(parts) + counted


def _unit_lines(ws: Workspace, hid: str) -> list[str]:
    """What the plan does about a column the snapshot flags as recorded in another unit."""
    program = programs.current(ws, hid)
    if program is None:
        return []
    lines = []
    for u in programs.unit_limitations(ws, hid, program.model_dump(mode="json")):
        levels = ", ".join(u["levels"])
        where = f"{u['column']} is recorded in another unit where {u['by']} is {levels}"
        if u["how"] == "excludes":
            lines.append(f"  Rows left out: {where}; the population excludes those rows.")
        elif u["how"] == "keeps":
            said = _clip(u["reason"], _SOURCE_SHOWN)
            lines.append(
                f"  Kept at your request: {where} (you wrote: {said}); "
                "the estimate mixes two units."
            )
        else:
            lines.append(f"  Limit: {where}; the program does not handle it.")
    return lines


def _break_lines(ws: Workspace, hid: str) -> list[str]:
    """What the plan does about a column with a unit break that the program reads."""
    program = programs.current(ws, hid)
    if program is None:
        return []
    return [
        f"  Limit: {b['column']} changes sharply where {b['by']} reaches {b['cut']:.0f}, which "
        "looks like a unit change; the program keeps it, so values on the two sides may be in "
        "different units."
        for b in programs.break_limitations(ws, hid, program.model_dump(mode="json"))
        if b["how"] != "handled"
    ]


def _share_words(found: dict[str, Any]) -> str:
    shares = found.get("shares") or {}
    if not shares:
        return "not computed"
    return ", ".join(f"{verdict} {share:.0%}" for verdict, share in shares.items() if share > 0)


def outcome_words(ws: Workspace) -> str:
    """How likely each verdict is under the plan, per hypothesis, read from the replicates of the
    design diagnosis; empty when no diagnosis holds them."""
    lines = []
    for h in hypotheses_of(ws):
        outcomes = (current_diagnosis(ws, h["id"]) or {}).get("outcomes")
        if outcomes:
            lines.append(
                f"{h['id']}: if the effect is the margin, {_share_words(outcomes['at_sesoi'])}; "
                f"if there is none, {_share_words(outcomes['at_null'])}."
            )
    if not lines:
        return ""
    return "\n".join(
        [
            "Chance of each verdict, from the design diagnosis at each test level, with no "
            "adjustment for the other hypotheses:",
            *lines,
        ]
    )


def _forecast_words(probability: float | None) -> str:
    return "none" if probability is None else f"{probability:g}"


def plan_words(ws: Workspace) -> str:
    """The plan the researcher is asked to lock, in plain words: for each hypothesis its exposure
    and outcome, the variables adjusted for, the smallest effect that matters with where it comes
    from, the test level, the forecast of the student, and the split of the
    rows. Nothing else of the plan is shown."""
    estimands = mapping(ws, "estimands")
    rules = mapping(ws, "decision_rules")
    dags = mapping(ws, "dags")
    student = mapping(ws, "student_forecasts")
    lines = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        estimand = estimands.get(hid) or {}
        exposure = (estimand.get("exposure") or {}).get("variable") or ", ".join(h["exposure"])
        outcome = (estimand.get("outcome") or {}).get("variable") or ", ".join(h["outcome"])
        rule = rules.get(hid)
        # what the researcher typed when code converted it, never only the converted number
        value = margin_said(ws, hid) or (rule or {}).get("sesoi") or "none"
        margin = f"{value} ({margin_source_words(ws, hid, rule)})" if rule else "not set"
        lines += [
            f"{hid}{' (primary)' if h['primary'] else ''}: {exposure} -> {outcome}",
            f"  Adjusts for: {_adjustment_words(dags.get(hid), _covariates(ws, hid))}"
            f"{covariates.question_tag(ws, hid)}.",
            *[
                f"  Added at your request: {name} (you wrote: {_clip(reason, _SOURCE_SHOWN)}); "
                "code did not choose it."
                for name, reason in sorted(covariates.added_of(ws, hid).items())
            ],
            *[
                f"  Left out at your request: {name} (you wrote: {_clip(reason, _SOURCE_SHOWN)}); "
                "the estimate is not adjusted for it."
                for name, reason in sorted(programs.waived_of(ws, hid).items())
            ],
            *_unit_lines(ws, hid),
            *_break_lines(ws, hid),
            *([rows] if (rows := choices.rows_line(ws, hid)) else []),
            f"  Smallest effect that matters: {margin}.",
            f"  Tested at level {diagnosis_alpha(ws, hid):.4g}.",
            f"  Your forecast: {_forecast_words(student.get(hid))}.",
        ]
    if not lines:
        return ""
    alpha = limits_of(ws).alpha
    lines.append(f"Level {alpha} for the whole study, shared across the hypotheses.")
    lines.append(f"Rows: {_split_words(ws)}.")
    lines.append(
        "To change the plan, answer no and type what to change, for example which variable to "
        "drop from an adjustment set."
    )
    return "\n".join(lines)


def capped_lines(ws: Workspace) -> list[str]:
    """One sentence per hypothesis whose design diagnosis stopped at its time cap: how many of
    the simulated tables the stage asks for ran, and what follows for the power and the
    false-positive rate, which both come from those tables."""
    limits = limits_of(ws)
    lines = []
    for h in hypotheses_of(ws):
        entry = current_diagnosis(ws, h["id"])
        if not entry or not entry.get("stopped_by_time_cap"):
            continue
        power = entry["power"]
        lines.append(
            f"{h['id']}: the simulation that measures what the design can detect stopped at its "
            f"time cap after {power['reps']} of {limits.power_reps} simulated tables. "
            f"The power {power['value']:.2f} (Monte Carlo error {power['mcse']:.2f}) and the "
            "false-positive rate rest on fewer runs than planned, so they are less certain."
        )
    return lines


LOCK_NOTE = (
    "Locking records the plan before any result. It does not make the plan correct: a flaw in "
    "the plan stays in every result."
)


def power_lines(ws: Workspace) -> list[str]:
    """What each design can detect, as the lock question shows it: the measured power at the
    smallest effect that matters and the label it allows, or in words that no power is measured
    and why."""
    rules = mapping(ws, "decision_rules")
    lines = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        rule = rules.get(hid)
        if rule is None:
            continue
        entry = current_diagnosis(ws, hid) or {}
        power = entry.get("power") or {}
        if entry.get("light") or "value" not in power:
            measured = "power not measured"
        else:
            measured = (
                f"power {power['value']:.2f} (Monte Carlo error {power['mcse']:.2f}) at the "
                "smallest effect that matters"
            )
        lines.append(
            f"{hid}: {measured}, so the result is labelled {rule['label']}. "
            f"{label_reason(ws, hid, rule)}"
        )
    return ["What each design can detect:", *lines] if lines else []


def open_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns of ``hid`` whose order with the exposure is a premise nobody ruled: every one,
    whatever a projection foresees, since a projection from the exploration rows is no test."""
    from logos_experiment_design import timing  # noqa: PLC0415

    # a column whose order stands on a ground code checked is a stated premise, not an open one,
    # and one the researcher placed before the exposure is ruled, whatever the plan does with it
    done = timing.settled(ws, hid) | set(ledger.standing_orders(ws, hid)) | set(left_out(ws, hid))
    return [c for c in timing.impact_of(ws, hid) if c not in done]


def left_out(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns the researcher placed before the exposure of ``hid`` that the plan does not
    adjust for, each with the reason the researcher gave to leave it out, or "" when they gave
    none (``ledger.left_out_by_researcher``)."""
    from logos_experiment_design import timing  # noqa: PLC0415

    theirs = ledger.left_out_by_researcher(ws, hid)
    return {
        c: theirs[c].reason if c in theirs else ""
        for c, word in timing.words_of(ws, hid).items()
        if word == timing.BEFORE and not timing.held_in_plan(ws, hid, c)
    }


def order_columns(ws: Workspace) -> tuple[list[str], list[str]]:
    """The columns whose order with the exposure no record rules, and the exposures they
    concern. A premise that stands on a ground is shown with its ground and is not asked again:
    the researcher overrules it by answering no and saying so."""
    columns: list[str] = []
    exposures: list[str] = []
    for h in hypotheses_of(ws):
        found = open_columns(ws, h["id"])
        if found:
            columns += [c for c in found if c not in columns]
            exposures += [e for e in h.get("exposure") or [] if e not in exposures]
    return columns, exposures


def premise_words(ws: Workspace) -> str:
    """Each premise about a column's order that the foreseen claim of the plan turns on, with its
    state, and the orders the records settle that no exposure reads (a stated limit); empty when
    there are none."""
    from logos_experiment_design import timing  # noqa: PLC0415

    lines = []
    askable = False  # an order the timing question can still place
    for h in hypotheses_of(ws):
        hid = h["id"]
        claim = outlook.foresee(ws, hid) or {}
        reasons = ledger.standing_orders(ws, hid)
        lines += [
            f"- {hid}: {c} came before the exposure: standing, stated by an agent and not "
            f"confirmed ({reasons.get(c, 'no reason recorded')})"
            for c in claim.get("assumes") or []
        ]
        unsure = timing.cannot_tell(ws, hid)
        opened = [c for c in open_columns(ws, hid) if c not in unsure]
        askable = askable or bool(opened) or bool(claim.get("assumes"))
        lines += [
            f"- {hid}: when {c} was recorded: open, no record rules it; the answer under each "
            "order is locked, and the claim says whether they agree"
            for c in opened
        ]
        lines += [
            f"- {hid}: {c} left out by you: {why}"
            if why
            else f"- {hid}: you placed {c} before the exposure; the plan does not adjust for it"
            for c, why in left_out(ws, hid).items()
        ]
        lines += [
            f"- {hid}: the researcher could not tell when {c} was recorded; its order stays "
            "unconfirmed, a stated limit of the plan"
            for c in unsure
        ]
    lines += [
        f"- {column}: {why}; the order is a stated limit of the plan"
        for column, why in timing.orders_unread(ws).items()
    ]
    lines += [
        f"- {column}: you called it a common cause in the hypothesis stage ({role.id}) and "
        f"said its order is {order.value} here ({order.id}); the order you gave here was used"
        for column, (role, order) in sorted(ledger.order_conflicts(ws).items())
    ]
    if not lines:
        return ""
    return "\n".join(
        [
            "The claim rests on these premises:",
            *lines,
            "The orders above stay as stated: approve to lock the plan with them as limits, or "
            "reject it."
            + (" To place a column, answer the timing question again." if askable else ""),
        ]
    )


def workbench_question_words(ws: Workspace, explanation: str) -> str:
    """The question of the lock: the design in words, as code reads the plan, then each
    choice of the agent with its reason, apart from what code decided and what the researcher
    answered, the hypotheses set aside, the agent's reading under its own name (a sentence of the
    agent is not a fact of the plan), the first answers, what was not done before the lock, the
    risks the reviewer raised, and the request for the teach-back sentence."""
    risks.record_missing(ws)
    shown_elsewhere = {workbench.REVIEW_FINDING_OPEN}
    gaps = [g["text"] for g in workbench.gaps_of(ws) if g["kind"] not in shown_elsewhere]
    gaps += [
        f"{hid}: no first answer ({answer.get('reason')})"
        for hid, answer in (ws.get(workbench.FIRST_ANSWERS) or {}).items()
        if "estimate" not in answer
    ]
    reading = explanation.strip()
    asked_head = "Your requests and where each stands:"
    chosen = choices.choice_lines(ws)
    foreseen = outlook.lines(ws)
    parts = [
        # the open decision leads: the foreseen claim, then each premise it rests on
        "\n".join(["What this plan is likely to conclude:", *foreseen]) if foreseen else "",
        premise_words(ws),
        "\n".join(f"- {line}" for line in described.lines(ws)),
        plan_words(ws),
        "\n".join([AGENT_CHOICES, *[f"- {line}" for line in chosen]]) if chosen else "",
        "\n".join(considered_lines(ws)),
        "\n".join(own_question_lines(ws)),
        "\n".join(f"Set aside: {line}" for line in set_aside_words(ws)),
        "\n".join(power_lines(ws)),
        "\n".join([AGENT_READING, reading]) if reading else "",
        "\n".join(carried_lines(ws)),
        "\n".join([GAPS_HEAD, *[f"- {g}" for g in gaps]]) if gaps else "",
        "\n".join(capped_lines(ws)),
        "\n".join(risks.risk_lines(ws)),
        "\n".join([asked_head, *asked.lines(ws)]) if asked.held(ws) else "",
        "\n".join(folded.lines(ws)),
        LOCK_NOTE,
        TEACH_BACK_ASK,
    ]
    return "\n\n".join(p for p in parts if p)


def lock_question_words(ws: Workspace, explanation: str = "") -> str:
    """The question of the lock (``workbench_question_words``). Asked again after the researcher
    did not lock, it opens with that and with what changed in the records of the plan since the
    last ask, so no ask shows the screen of the one before."""
    body = workbench_question_words(ws, explanation)
    return f"{again}\n\n{body}" if (again := _asked_again(ws)) else body


def _asked_again(ws: Workspace) -> str:
    """The opening of a lock question that follows an ask the researcher did not approve; empty
    for the first. The records of each ask are kept under its number, so describing one ask twice
    says the same."""
    earlier = sum(1 for e in ws.decision_entries() if e.action == LOCK_PLAN)
    now = {r["id"]: r for r in ledger.plan_records(ws, order_columns(ws)[0])}
    held = dict(ws.get(LOCK_ASKS) or {})
    held.setdefault(str(earlier), now)
    if held != ws.get(LOCK_ASKS):
        put(ws, LOCK_ASKS, held, Actor.code)
    if earlier == 0:
        return ""
    before = held.get(str(earlier - 1))
    if before is None:
        changed = []
    else:
        changed = sorted(i for i in {*before, *now} if before.get(i) != now.get(i))
    seen = f"Changed since your last answer: {', '.join(changed)}" if changed else NO_CHANGE
    return f"{NOT_LOCKED}\n{seen} (ask {earlier + 1})"


def change_asked(named: list[str]) -> str:
    """Why an approving reply that names records of the plan locks nothing."""
    return (
        f"nothing is locked: the researcher's reply asks to change {', '.join(named)}. Their "
        "words are kept as an objection to each; choose each part again with its tool (the new "
        "record is theirs), then call lock_plan again, which asks them again"
    )


def mediated_refusal(ctx: RunContext, ws: Workspace) -> str | None:
    """Why the plan cannot lock on a set that adjusts for a column said to be a mediator: the
    researcher has not decided (they are asked now, once), or removed it and the set still holds
    it."""
    for h in hypotheses_of(ws):
        held = _covariates(ws, h["id"])
        kept, refusal = mediated.settle(ctx, ws, h["id"], held)
        if refusal:
            return refusal
        if kept != held:
            return (
                f"{h['id']}: the researcher removed {', '.join(c for c in held if c not in kept)} "
                f"from the set; call set_adjustment for {h['id']} again, which leaves it out"
            )
    return None


def _lock(ctx: RunContext, args: LockArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := lock_refusal(ws) or mediated_refusal(ctx, ws) or described.refusal(ctx, ws):
        return refuse(reason)
    said = answer_text()
    if reason := folded.apply(ctx, ws, said):
        return refuse(reason)
    # the lines that changed a part are not an objection and not the teach-back sentence
    said = folded.without_lines(said)
    if said and (named := ledger.object_to(ws, said)):
        # a reply that approves and names a record to change is a change request, not a lock
        return refuse(change_asked(named))
    if not said:
        return refuse(TEACH_BACK_MISSING)
    put(ws, "teach_back", {"text": said, "by": LOCKED_BY}, Actor.agent)
    risks.record_gaps(ws)
    risks.record_missing(ws)
    ledger.approve_adjustments(ws)
    ledger.sync_all(ws)
    plan = assemble(ws)
    lock = lock_for(ws, plan, LOCKED_BY, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    put(ws, "lock_renders", items.render_hashes(ws), Actor.code)
    put(ws, "lock", lock.model_dump(mode="json"), Actor.agent)
    return {"ok": True, "spec_hash": lock.spec_hash}


REOPEN_NOTE = (
    "The plan was locked with your approval. Reopening it lets the agent change the plan; the "
    "lock is then asked of you again, and nothing goes to the execution stage until you lock it."
)


def reopen_words(args: Any) -> str:
    return "\n\n".join(
        [f"The agent asks to reopen the locked plan to change this: {args.change}", REOPEN_NOTE]
    )


def _reopen(_ctx: RunContext, _args: ReopenArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get("lock") is None:
        return refuse("the plan is not locked: nothing to reopen")
    put(ws, "lock", None, Actor.agent)
    put(ws, "lock_renders", None, Actor.code)
    return {"ok": True, "next": "change the plan, then call lock_plan, which asks the researcher"}


def lock_records(_args: Any) -> dict[str, Any]:
    """The plan as data beside the lock question: each record in force the designs rest on, with
    its id, so the researcher can object to one by naming it in a typed reply."""
    ws = current_workspace()
    if ws.get("lock") is None:
        ledger.sync_all(ws)
    return {"records": ledger.plan_records(ws, order_columns(ws)[0])}


def record_objection(ctx: RunContext, _args: Any, text: str) -> dict[str, Any] | None:
    """Apply the lines of the reply that set a part (``margin H1: 0.3``), then keep the rest as an
    objection to each record of the plan it names. The lines applied are not given to the reader of
    the words: ``WORDS_LEFT`` holds what stays for it."""
    ws = current_workspace()
    told: dict[str, Any] = {}
    if reason := folded.apply(ctx, ws, text):
        told["not_applied"] = reason
    left = folded.without_lines(text)
    told[WORDS_LEFT] = left
    if left and (named := ledger.object_to(ws, left)):
        told["objected"] = named
        told["next"] = (
            "the researcher objects to these records in their own words; choose each part "
            "again with its tool, and the record of the new choice is theirs"
        )
    return told


OBJECT = "object"
OBJECT_WORDS = "The researcher objected to locking the plan and did not say why."


def lock_options(_args: Any) -> list[AskOption]:
    """The lock question's own options: approve, or object. Typed words under other are an
    objection too."""
    return [
        AskOption(
            id=APPROVE,
            label="Lock the plan (recommended)",
            description="Type your teach-back sentence with it; the plan, programs and golden "
            "outputs are pinned.",
        ),
        AskOption(
            id=OBJECT,
            label="I object: the plan is not right yet",
            description="Nothing is locked; choose Other and type what is wrong, and it stays "
            "open until the agent has done it or declined it with a reason.",
        ),
    ]


def object_to_lock(_ctx: RunContext, _args: Any, chosen: str) -> dict[str, Any] | None:
    """The researcher's pick of ``object``: an open request, in their words when they typed any."""
    if chosen != OBJECT:
        return None
    ws, words = current_workspace(), answer_text() or OBJECT_WORDS
    asked.add(ws, [words], ledger.STAGE)
    return {
        **(record_objection(_ctx, _args, words) or {}),
        "next": "the researcher objects to the lock: it is an open request; close it with "
        "answer_request (done by a tool that changed the plan, or declined with why, which they "
        "read), then call lock_plan again",
    }


def lock_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "lock_plan",
                "Ask the researcher to lock the plan. It needs an estimand and a program with a "
                "golden output on the twin for each hypothesis; every other open part is a gap "
                "the plan states. The lock pins the plan, the programs and the golden outputs. "
                "The researcher approves the call with a teach-back sentence.",
                LockArgs,
                _lock,
                mutates=True,
            ),
            LOCK_PLAN,
            describe=lambda args: lock_question_words(
                current_workspace(), getattr(args, "explanation", "") or ""
            ),
            data=lock_records,
            on_words=record_objection,
            options=lock_options,
            on_option=object_to_lock,
            precheck=lambda _args: requests_open(current_workspace()),
        ),
        HarnessTool(
            Tool(
                "reopen_lock",
                "Ask the researcher to reopen the locked plan, when it must change: a tool that "
                "changes the plan refuses while it is locked. Say what must change and why. Once "
                "they approve, change the plan and call lock_plan again.",
                ReopenArgs,
                _reopen,
                mutates=True,
            ),
            REOPEN_LOCK,
            describe=reopen_words,
        ),
    ]
