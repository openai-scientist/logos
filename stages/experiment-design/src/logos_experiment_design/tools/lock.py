"""lock_plan: pin the plan, its programs and golden outputs. Only the researcher locks."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_ref,
    answer_text,
    current_workspace,
    load_views,
)
from logos_engine.harness import requests as asked
from logos_engine.harness.actions import APPROVE
from logos_engine.harness.alternatives import chosen_key, options_of, plain_words
from logos_engine.harness.loop import WORDS_LEFT
from logos_engine.i18n.catalog import NO_CHANGE, NOT_LOCKED
from pydantic import BaseModel, Field

from logos_experiment_design import covariates, items, ledger, programs
from logos_experiment_design import plan as plan_module
from logos_experiment_design.chosen import code_gate_lines, exploratory_findings
from logos_experiment_design.chosen import lock_lines as chosen_lock_lines
from logos_experiment_design.earlier import carried_lines
from logos_experiment_design.lock_words import say
from logos_experiment_design.plan import assemble, current_diagnosis, label_reason, lock_for
from logos_experiment_design.timing import unadjusted_columns
from logos_experiment_design.tools import bank_design, described, folded, mediated, teach_back
from logos_experiment_design.tools.aside import set_aside_words
from logos_experiment_design.tools.common import first, refuse
from logos_experiment_design.tools.decision import margin_source_words
from logos_experiment_design.tools.own_question import considered_lines, own_question_lines
from logos_experiment_design.workbench import choices, facts, outlook, risks
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workspace import (
    ALL_ROWS,
    SPLIT_CHOICE,
    diagnosis_alpha,
    exploration_rows,
    exploring,
    hypotheses_of,
    limits_of,
    mapping,
    margin_said,
    no_split,
    part_rows,
    put,
    round_of,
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


#: How far the first round tries directions on the exploration rows. The execution stage reads
#: the one approved (``explore_scope`` of the plan's diagnosis): ``narrow`` follows no direction
#: beyond the researcher's question, ``wide`` adds subgroups and modifiers from the columns the plan
#: names, ``free`` lets the agent try every reasonable direction up to the tree caps.
SCOPES = ("narrow", "wide", "free")


def _scope_label(scope: str) -> str:
    return say(f"scope_{scope}", current_workspace().ctx.language)


def _scope_does_of(scope: str) -> str:
    return say(f"does_{scope}", current_workspace().ctx.language)


class ScopeNote(BaseModel):
    scope: Literal["narrow", "wide", "free"]
    does: str = Field(
        max_length=200,
        description="One line: what this scope would try for this student's question. State no "
        "number of your own.",
    )


class LockArgs(BaseModel):
    explanation: str = Field(
        default="",
        max_length=1500,
        description="Your reading of the design for the researcher, in the language of the run: "
        "what it compares, what it adjusts for and why, which explanations it can tell apart "
        "and which it cannot, and what limits it. Write a number only as {{ref}}. Shown in the "
        "opening of the lock question, as your reading. When the researcher's last reply does "
        "not fit the current hypotheses, quote the relevant words, explain why using the "
        "current IDs and exposures, propose a tentative reading, and ask one clarifying "
        "question. Do not change a different hypothesis on an assumed intention.",
    )
    scope: Literal["narrow", "wide", "free"] = Field(
        default="wide",
        description="First round only: how far to try directions on the exploration rows. "
        "narrow: the student's question only; wide: also subgroups and modifiers from the plan's "
        "own columns; free: every reasonable direction up to the tree caps. Your pick is shown "
        "first and recommended; the other two are offered beside it.",
    )
    scope_notes: list[ScopeNote] = Field(
        default_factory=list,
        description="First round only: for each scope you want to word, one line of what it "
        "would try for this question. Code keeps a line that holds no number the question does "
        "not and words the others itself.",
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
    if not exploring(ws) and (refusal := after_held(ws)):
        return refusal
    if others := items.unmet(ws):
        return (
            "the lock needs an estimand of each hypothesis and a program with a golden output on "
            "the twin: " + first(others)
        )
    return None


def _unlockable(ws: Workspace) -> str | None:
    """Every reason the lock will be refused that needs no answer of the researcher, so they are
    never asked to lock a plan that code refuses."""
    if refusal := requests_open(ws):
        return refusal
    if ws.get("lock") is not None and items.check_lock(ws).ok:
        return None
    return lock_refusal(ws) or (None if exploring(ws) else described.stuck(ws))


def _owned(ws: Workspace, hid: str, column: str) -> bool:
    """Whether the researcher decided, with their reason, to keep adjusting for ``column``."""
    kept = ledger.mediated_answer(ws, hid, column)
    return kept is not None and kept.value == ledger.KEPT_ADJUSTING


def _after_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns the plan of ``hid`` adjusts for that the researcher said the exposure could
    have changed, and whose adjustment they did not keep with their reason."""
    return [
        c
        for c in _covariates(ws, hid)
        if ledger.researcher_tier(ws, c) == "after" and not _owned(ws, hid, c)
    ]


def after_held(ws: Workspace) -> str | None:
    """Why the plan cannot lock on a set that adjusts for a column the researcher said came after
    the exposure: only their own answer, to keep adjusting for it with their reason, lets it stay.
    None when no such column is held."""
    for h in hypotheses_of(ws):
        hid = h["id"]
        if held := _after_columns(ws, hid):
            return (
                f"{hid}: the plan adjusts for {', '.join(held)}, which you said the exposure "
                "could have changed, so adjusting for it would hide part of the effect: call "
                f"set_adjustment for {hid} again without it"
            )
    return None


#: The gap kinds the first round records instead of refusing or asking (see ``explore_gaps``).
ADJUSTS_AFTER, MEDIATOR_OPEN, DESCRIBED_DIFFERS = (
    "adjusts_after_exposure",
    "mediator_not_decided",
    "adjustment_described_differs",
)


def explore_gaps(ws: Workspace) -> None:
    """In the first round what the confirmation round refuses or asks becomes a gap of the plan,
    recorded again each time: an adjustment for a column the researcher said the exposure could
    have changed, a mediator nobody decided on, and a set the review describes differently from the
    program. The tries of the first round are exploration; the test round settles each."""
    for kind in (ADJUSTS_AFTER, MEDIATOR_OPEN, DESCRIBED_DIFFERS):
        workbench.drop_gaps(ws, kind)
    for h in hypotheses_of(ws):
        hid = h["id"]
        if held := _after_columns(ws, hid):
            workbench.add_gap(
                ws,
                ADJUSTS_AFTER,
                hid,
                f"{hid}: the design adjusts for {', '.join(held)}, which you said the exposure "
                "could have changed, so the estimate may hide part of the effect",
            )
        if open_ := [
            c
            for c in _covariates(ws, hid)
            if c in ledger.mediated_columns(ws, hid) and ledger.mediated_answer(ws, hid, c) is None
        ]:
            workbench.add_gap(
                ws,
                MEDIATOR_OPEN,
                hid,
                f"{hid}: the design adjusts for {', '.join(open_)}, which may be a step between "
                "the exposure and the outcome; nobody decided",
            )
        missing, extra = described.differences(ws, hid)
        if (missing or extra) and mapping(ws, described.ANSWERED).get(hid) != [*missing, *extra]:
            workbench.add_gap(ws, DESCRIBED_DIFFERS, hid, described.words(hid, missing, extra))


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
    fractions = split.get("fractions") or {}
    lang = ws.ctx.language
    if split_kind(ws) == ALL_ROWS:
        return say("split_all_rows", lang)
    if not fractions:
        return say("split_none", lang)
    parts = [
        f"{name} {round(share * 100)}%"
        + (say("rows_count", lang, n=n) if (n := part_rows(ws, name)) is not None else "")
        for name, share in fractions.items()
    ]
    incomplete = split.get("n_rows") is not None and split.get("n_rows") != split.get("n_complete")
    return ", ".join(parts) + (say("split_counted", lang) if incomplete else "")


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
    gaps += bank_design.question_gaps(ws) + bank_design.threat_gaps(ws)
    lang = ws.ctx.language
    gaps += [
        say("no_first_answer", lang, hid=hid, reason=answer.get("reason"))
        for hid, answer in (ws.get(workbench.FIRST_ANSWERS) or {}).items()
        if "estimate" not in answer
    ]
    reading = explanation.strip()
    asked_head = say("asked_head", lang)
    chosen = choices.choice_lines(ws)
    foreseen = outlook.lines(ws)
    parts = [
        "\n".join([say("agent_reading", lang), reading]) if reading else "",
        # what code computed on the exploration rows leads: the researcher reads the same numbers
        facts.head(ws).rstrip(),
        # the open decision leads: the foreseen claim, then each premise it rests on
        "\n".join([say("likely_head", lang), *foreseen]) if foreseen else "",
        premise_words(ws),
        "\n".join(f"- {line}" for line in described.lines(ws)),
        plan_words(ws),
        "\n".join([say("agent_choices", lang), *[f"- {line}" for line in chosen]])
        if chosen
        else "",
        "\n".join(considered_lines(ws)),
        "\n".join(own_question_lines(ws)),
        "\n".join(say("set_aside", lang, line=line) for line in set_aside_words(ws)),
        "\n".join(power_lines(ws)),
        "\n".join(carried_lines(ws)),
        "\n".join([say("gaps_head", lang), *[f"- {g}" for g in gaps]]) if gaps else "",
        "\n".join(capped_lines(ws)),
        "\n".join(risks.risk_lines(ws)),
        "\n".join([asked_head, *asked.lines(ws)]) if asked.held(ws) else "",
        "\n".join(folded.lines(ws)),
        "\n".join(teach_back.lines(ws)),
        say("lock_note", lang),
        say("teach_back_ask", lang),
    ]
    return "\n\n".join(p for p in parts if p)


#: The most hypotheses, limits and adjustment columns a short gate names; the stage report holds
#: the rest.
_GATE_HYPOTHESES = 4
_GATE_LIMITS = 3
_GATE_COLUMNS = 8
_GATE_LINE = 140


def _sentence(text: str) -> str:
    return _clip(text, _GATE_LINE)


def _columns_words(ws: Workspace, hid: str) -> str:
    """The columns the design of ``hid`` adjusts for, a few by name."""
    dag = mapping(ws, "dags").get(hid)
    names = list((dag or {}).get("adjustment_set") or _covariates(ws, hid))
    lang = ws.ctx.language
    if not names:
        return say("nothing", lang)
    shown = ", ".join(names[:_GATE_COLUMNS])
    if len(names) > _GATE_COLUMNS:
        return say("columns_more", lang, names=shown, n=len(names) - _GATE_COLUMNS)
    return shown


def _exposure_outcome(ws: Workspace, h: dict[str, Any]) -> str:
    estimand = mapping(ws, "estimands").get(h["id"]) or {}
    exposure = (estimand.get("exposure") or {}).get("variable") or ", ".join(h["exposure"])
    outcome = (estimand.get("outcome") or {}).get("variable") or ", ".join(h["outcome"])
    return f"{exposure} -> {outcome}"


def direction_words(ws: Workspace, explanation: str = "") -> str:
    """The question of the first round, short: the questions to try, the approaches, the rows and
    the main limits. Every other part of the plan is in the stage report."""
    explore_gaps(ws)
    risks.record_missing(ws)
    hypotheses = hypotheses_of(ws)
    rows = exploration_rows(ws)
    lang = ws.ctx.language
    lines = [say("locks_first", lang)]
    if reading := explanation.strip():
        lines.append(say("agent_reading_line", lang, text=reading))
    lines.append(say("directions_head", lang))
    lines.extend(risks.risk_lines(ws))
    for h in hypotheses[:_GATE_HYPOTHESES]:
        hid = h["id"]
        family = (mapping(ws, "programs").get(hid) or {}).get("family") or say("no_model", lang)
        forks = len(plan_module.robustness_forks(ws, hid))
        lines.append(
            say(
                "direction_line",
                lang,
                hid=hid,
                primary=say("primary", lang) if h["primary"] else "",
                pair=_exposure_outcome(ws, h),
                family=family.replace("_", " "),
                columns=_columns_words(ws, hid),
                forks=say("forks", lang, n=forks, s="s" if forks != 1 else "") if forks else "",
            )
        )
        lines.extend(facts.estimate_lines(ws, hid))
    if len(hypotheses) > _GATE_HYPOTHESES:
        lines.append(say("more_questions", lang, n=len(hypotheses) - _GATE_HYPOTHESES))
    lines.append(
        say("rows_exploration", lang, count=say("rows_count", lang, n=rows) if rows else "")
    )
    # a column the agent proposed and code left out comes first: the adjustment line above must not
    # read as a free choice of "nothing"
    held = sorted(workbench.gaps_of(ws), key=lambda g: g["kind"] != "proposed_column_refused")
    gaps = [workbench.gap_text(g) for g in held]
    gaps += bank_design.question_gaps(ws) + bank_design.threat_gaps(ws)
    if gaps:
        lines.append(say("main_limits", lang))
        lines += [f"- {g}" for g in gaps[:_GATE_LIMITS]]
        if len(gaps) > _GATE_LIMITS:
            lines.append(say("more_in_report", lang, n=len(gaps) - _GATE_LIMITS))
    return "\n".join(lines)


def _prior_look_words(ws: Workspace) -> str:
    lang = ws.ctx.language
    tried = round_of(ws).get("tried")
    where = say("after_tried", lang, n=tried) if tried else say("from_tried", lang)
    return say("prior_look", lang, where=where)


def _confirmation_part(ws: Workspace):
    """The ledger's entry for the confirmation rows of this run's file, or None when the views or
    the split's mask are not known or no earlier lock fixed them. The Platform refuses a lock on
    any confirmation part of the file an earlier run opened, whatever split drew its rows, so
    one opened under any mask is the entry (all such runs counted); otherwise the entry of this
    run's own mask."""
    mask = split_of(ws).get("mask_digest")
    views = load_views(ws.ctx)
    if views is None or not mask or no_split(ws):
        return None
    parts = [
        p
        for p in views.partitions
        if p.part == "confirmation" and p.snapshot_sha256 == views.snapshot_sha256
    ]
    if opened := [p for p in parts if p.state == "unsealed"]:
        return opened[0].model_copy(
            update={
                "run_ids": sorted({r for p in opened for r in p.run_ids}),
                "count": sum(p.count for p in opened),
            }
        )
    return next((p for p in parts if p.rows == mask), None)


def confirmation_spent(ws: Workspace) -> bool:
    """Whether earlier runs opened the results held for the confirmation rows."""
    found = _confirmation_part(ws)
    return found is not None and found.state == "unsealed"


def _spent_for_lock(ws: Workspace) -> bool:
    """Whether a confirmatory lock is out of reach: the confirmation rows are spent and the
    researcher has not chosen every row. The Platform refuses such a lock at the stage, so the
    question offers the choices that remain."""
    return confirmation_spent(ws) and split_kind(ws) != ALL_ROWS


def partition_lines(ws: Workspace) -> list[str]:
    """The state of the confirmation rows and the reserve, from the partition ledger of the
    project views, so the researcher meets it before they lock. It states facts only: whether to
    lock a plan the Platform refuses is theirs to decide. Empty when the views or the split's mask
    are not known."""
    if load_views(ws.ctx) is None or not split_of(ws).get("mask_digest") or no_split(ws):
        return []
    lang = ws.ctx.language
    confirmation = _confirmation_part(ws)
    if split_kind(ws) == ALL_ROWS:
        lines = []  # the rows line already says there is no confirmation part
    elif confirmation is None:
        lines = [say("partition_unseen", lang)]
    elif confirmation.state == "unsealed":
        lines = [
            say("partition_spent", lang, count=confirmation.count, own=len(confirmation.run_ids))
        ]
    else:
        lines = [say("partition_sealed", lang)]
    if reserve := part_rows(ws, "reserve"):
        lines.append(say("partition_reserve", lang, n=reserve))
    return lines


def partition_facts(ws: Workspace) -> dict[str, Any] | None:
    """The state of the confirmation rows for a confirmation round, read from the project views
    before any question is asked: ``unseen`` (no earlier lock fixed them), ``sealed`` (a lock
    did, nothing opened), or ``spent`` (earlier runs opened the results held for them), with the
    runs that did, the reserve rows and the words the lock question will use. None in the first
    round, and when the views or the split's mask are not known."""
    if exploring(ws) or not partition_lines(ws):
        return None
    found = _confirmation_part(ws)
    state = "unseen" if found is None else ("spent" if found.state == "unsealed" else "sealed")
    return {
        "confirmation": state,
        "earlier_runs": found.count if found else 0,
        "own_runs": len(found.run_ids) if found else 0,
        "reserve_rows": part_rows(ws, "reserve") or 0,
        "every_row_choice": split_kind(ws) == ALL_ROWS,
        "words": partition_lines(ws),
    }


def _detect_words(ws: Workspace, hid: str) -> str:
    lang = ws.ctx.language
    rule = mapping(ws, "decision_rules").get(hid)
    if rule is None:
        return say("no_margin", lang, hid=hid)
    value = margin_said(ws, hid) or rule.get("sesoi")
    shown = plan_module._rule(ws, hid) or {}  # noqa: SLF001
    unit = f" ({shown['sesoi_unit']})" if shown.get("sesoi_unit") else ""
    # the two recorded values side by side, in the unit of the margin: the reader compares them
    detects = (
        say("detects", lang, power=f"{shown['mde_power']:.0%}", mde=f"{shown['mde']:g}", unit=unit)
        if "mde" in shown
        else say("power_unmeasured", lang)
    )
    if value is None:
        return say("margin_unset", lang, detects=detects)
    return say("margin_set", lang, value=value, unit=unit, detects=detects)


def confirm_words(ws: Workspace, explanation: str = "", again: str = "") -> str:
    """The lock of the second round, a short card. The lines the researcher decides on come
    first, because a gate shows only the start of a long question: the state of the confirmation
    rows, the rows, and what they decide. Then what is compared, adjusted for what, what effect it
    can detect, each chosen finding as its own analysis with its method. Gaps, decided lines and
    review points are in the stage report. ``again`` (what changed since the last ask) follows the
    decision lines."""
    risks.record_missing(ws)
    lang = ws.ctx.language
    lines = [
        *partition_lines(ws),
        say("rows_line", lang, rows=_split_words(ws)),
        # a spent partition already says what the researcher chooses, and no lock is offered
        *([] if _spent_for_lock(ws) else [say("you_decide", lang)]),
    ]
    if reading := explanation.strip():
        lines.append(say("agent_reading_line", lang, text=reading))
    lines.extend(teach_back.lines(ws))
    lines.extend(code_gate_lines(ws))
    lines.extend(risks.risk_lines(ws))
    if again:
        lines.append(again)
    lines.append(_prior_look_words(ws))
    for h in hypotheses_of(ws)[:_GATE_HYPOTHESES]:
        hid = h["id"]
        program = plan_module.main_program(ws, hid)
        lines += [
            f"{hid}: {_exposure_outcome(ws, h)}",
            say("adjusted_for", lang, columns=_columns_words(ws, hid)),
            *(
                [say("unadjusted_for", lang, columns=", ".join(left))]
                if (left := unadjusted_columns(ws, hid))
                else []
            ),
            say(
                "level_line",
                lang,
                alpha=f"{diagnosis_alpha(ws, hid):.4g}",
                detect=_detect_words(ws, hid),
            ),
            *chosen_lock_lines(ws, hid, program.model_dump(mode="json") if program else {}),
        ]
    if gaps := bank_design.question_gaps(ws) + bank_design.threat_gaps(ws):
        lines.extend([say("main_limits", lang), *(f"- {g}" for g in gaps[:_GATE_LIMITS])])
        if len(gaps) > _GATE_LIMITS:
            lines.append(say("more_in_report", lang, n=len(gaps) - _GATE_LIMITS))
    lines.append(say("lock_note", lang))
    return "\n".join(lines)


def lock_question_words(ws: Workspace, explanation: str = "") -> str:
    """The short question of the round: the direction in the first, the lock of the test in the
    second (``workbench_question_words`` is the full text). Asked again after the researcher did
    not lock, it says so and what changed in the records of the plan since the last ask, so no
    ask shows the screen of the one before."""
    again = _asked_again(ws)
    if exploring(ws):
        body = direction_words(ws, explanation)
        return f"{again}\n\n{body}" if again else body
    return confirm_words(ws, explanation, again)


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
    if reason := lock_refusal(ws):
        return refuse(reason)
    if exploring(ws):
        # the first round asks nothing but the direction: what the test round refuses or asks
        # is a gap of the plan
        explore_gaps(ws)
        put(ws, "explore_scope", {"scope": args.scope}, Actor.agent)
    elif reason := mediated_refusal(ctx, ws) or described.refusal(ctx, ws):
        return refuse(reason)
    said = answer_text()
    exploration = exploratory_findings(ws)
    if reason := folded.apply(ctx, ws, said):
        return refuse(reason)
    if exploratory_findings(ws) != exploration:
        return refuse(
            "The chosen analysis stays exploratory. Ask the researcher to lock the revised plan."
        )
    # the lines that changed a part are not an objection and not the teach-back sentence
    said = folded.without_lines(said)
    if said and (named := ledger.object_to(ws, said)):
        # a reply that approves and names a record to change is a change request, not a lock
        return {**refuse(change_asked(named)), "clarification": _clarification(ws, answer_text())}
    if not said and not exploring(ws):
        return refuse(TEACH_BACK_MISSING)
    if said and not exploring(ws):
        # the sentence is the researcher's: it is set against the plan, never rewritten or parsed
        refusal, compared = teach_back.settle(ctx, ws, said)
        if refusal:
            return {**refuse(refusal), "clarification": _clarification(ws, answer_text())}
        put(ws, "teach_back", {"text": said, "by": LOCKED_BY, **compared}, Actor.agent)
    risks.record_gaps(ws)
    risks.record_missing(ws)
    ledger.approve_adjustments(ws)
    ledger.approve_floor_rules(ws)
    ledger.sync_all(ws)
    plan = assemble(ws)
    lock = lock_for(ws, plan, LOCKED_BY, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    put(ws, "lock_renders", items.render_hashes(ws), Actor.code)
    put(ws, "lock", lock.model_dump(mode="json"), Actor.agent)
    # the identity of this lock: every lock has the same id, only its spec hash tells two apart
    ctx.emit(
        "experiment_design.locked",
        {"lock_id": lock.id, "spec_hash": lock.spec_hash},
        "the plan was locked",
        check=False,
    )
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
    return {
        "records": ledger.plan_records(ws, order_columns(ws)[0]),
        "review_findings": risks.open_findings(ws),
    }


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
    if left:
        told["clarification"] = _clarification(ws, text)
        told["next"] = (
            "Read the researcher's exact words against the current hypotheses and record IDs. "
            "Apply a requested change with its tool when it fits. If it does not fit, explain "
            "why with the relevant words and current IDs, propose a tentative reading, and "
            "ask one clarifying question in lock_plan.explanation or ask_researcher. Say when "
            "you cannot infer a reading. Keep the plan until they clarify; do not repeat the "
            "same lock question without answering their words."
        )
    return told


def _clarification(ws: Workspace, words: str) -> dict[str, Any]:
    """The reply and current plan identities the agent needs to reason about its applicability."""
    return {
        "researcher_words": words,
        "hypotheses": [
            {"id": h["id"], "exposure": h["exposure"], "outcome": h["outcome"]}
            for h in hypotheses_of(ws)
        ],
        **lock_records(None),
    }


OBJECT = "object"
EXPLORE_ALL = "exploratory_all"
EXPLORE_ALL_WORDS = (
    "The researcher chose to lock the plan as exploratory: the confirmation rows were spent."
)
OBJECT_WORDS = "The researcher objected to locking the plan and did not say why."


def _scope_does(args: Any, held: str) -> dict[str, str]:
    """What each scope does, in the agent's words when its line holds no number the question
    lacks, else in the words of code."""
    said = {n.scope: n.does for n in getattr(args, "scope_notes", [])}
    return {
        s: plain_words(said.get(s, ""), [held, *map(_scope_does_of, SCOPES)]) or _scope_does_of(s)
        for s in SCOPES
    }


def scope_options(args: Any) -> list[AskOption]:
    """The first round's choices: how far the agent tries directions, its own pick first and
    recommended. Typed words under other are an objection, so no option objects."""
    does = _scope_does(args, direction_words(current_workspace(), ""))
    pick = args.scope
    rest = [(s, _scope_label(s), does[s]) for s in SCOPES if s != pick]
    return options_of(_scope_label(pick), does[pick], rest, pick_key=pick)


def scope_taken(args: Any, chosen: str) -> Any | None:
    """The lock call of the scope the researcher picked: the same call with that scope."""
    scope = chosen_key(chosen)
    return args.model_copy(update={"scope": scope}) if scope in SCOPES else None


def lock_options(args: Any) -> list[AskOption]:
    """The lock question's own options: approve, or object. Typed words under other are an
    objection too. The first round offers the scopes of the search, the second locks a test."""
    if exploring(current_workspace()):
        return scope_options(args)
    lang = current_workspace().ctx.language
    # the objection comes first: it is what an unanswered question stands on, and it locks nothing
    # (a lock needs the teach-back sentence the researcher types with it)
    options = [
        AskOption(
            id=OBJECT,
            label=say("option_object", lang),
            description=say("option_object_does", lang),
        ),
    ]
    if not _spent_for_lock(current_workspace()):
        options.append(
            AskOption(
                id=APPROVE,
                label=say("option_lock", lang),
                description=say("option_lock_does", lang),
            )
        )
    else:
        # the confirmation rows are spent: no confirmatory lock is offered, the researcher may
        # lock the plan as exploratory
        options.append(
            AskOption(
                id=EXPLORE_ALL,
                label=say("option_exploratory", lang),
                description=say("option_exploratory_does", lang),
            )
        )
    return options


def object_to_lock(_ctx: RunContext, _args: Any, chosen: str) -> dict[str, Any] | None:
    """The researcher's pick of ``object``: an open request, in their words when they typed any."""
    if chosen == EXPLORE_ALL:
        ws = current_workspace()
        put(
            ws,
            SPLIT_CHOICE,
            {"kind": ALL_ROWS, "reason": answer_text() or EXPLORE_ALL_WORDS},
            Actor.user,
            answer_ref=answer_ref(),
        )
        return {
            "next": "the researcher chose to lock this plan as exploratory, with every row and no "
            "confirmatory claim; call lock_plan again, which asks them to lock it"
        }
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
            take=scope_taken,
            on_option=object_to_lock,
            precheck=lambda _args: _unlockable(current_workspace()),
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
