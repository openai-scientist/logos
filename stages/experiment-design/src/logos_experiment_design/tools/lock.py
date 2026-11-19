"""lock_plan: pin the plan, its programs and golden outputs. Only the researcher locks."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from logos_contract import Inputs
from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, answer_text, current_workspace
from logos_engine.harness.actions import APPROVE
from pydantic import BaseModel, Field

from logos_experiment_design import covariates, items, ledger, programs
from logos_experiment_design.earlier import carried_lines
from logos_experiment_design.plan import assemble, current_diagnosis, label_reason, lock_for
from logos_experiment_design.preview import preview_words
from logos_experiment_design.timing import UNCONFIRMED_NOTE, adjusting_ids, timing_of
from logos_experiment_design.tools.aside import set_aside_words
from logos_experiment_design.tools.common import first, refuse
from logos_experiment_design.tools.comparison import comparison_pending
from logos_experiment_design.tools.decision import margin_source_words
from logos_experiment_design.tools.own_question import considered_lines, own_question_lines
from logos_experiment_design.tools.premortem import premortem_pending
from logos_experiment_design.tools.prior import prior_pending
from logos_experiment_design.tools.tiers import tiers_pending
from logos_experiment_design.tools.timing import timing_pending
from logos_experiment_design.workbench import choices, outlook, risks
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workspace import (
    diagnosis_alpha,
    hypotheses_of,
    limits_of,
    mapping,
    margin_said,
    own_earlier_runs,
    prior_knowledge_of,
    put,
    split_of,
)

LOCK_PLAN = "experiment_design.lock_plan"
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
        description="Workbench runs only: two or three plain sentences that read the design for "
        "the researcher, with no digits. Shown in the lock question under the plan, as your "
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
TEACH_BACK_ASK = (
    "Before you approve, type one sentence in your own words that says what this design can tell "
    "and what it cannot. The lock records it with the plan."
)
TEACH_BACK_MISSING = (
    "the lock needs the researcher's teach-back sentence: ask them to type one sentence that "
    "says what the design can tell and what it cannot in the answer that approves lock_plan, "
    "then call lock_plan again"
)


def lock_refusal(ws: Workspace) -> str | None:
    """Why the plan cannot be locked yet: another item is not met, code found a problem with the
    figure slots, the renders or the rehearsal, the researcher has not yet been asked which
    columns the exposure could have changed, what they have already seen of the data and what
    could explain a result opposite to the prediction, or a tier of the lock is open: the
    covariate set, or the rehearsal of a current program."""
    if ws.get("lock") is not None and items.check_lock(ws).ok:
        return "the plan is locked already"
    if others := items.unmet(ws):
        return "these items are not met: " + first(others)
    if found := items.build_problems(ws):
        return first(found)
    if workbench.on(ws):
        from logos_experiment_design.workbench.task import unmeasured_words

        return unmeasured_words(ws) or None
    return (
        comparison_pending(ws)
        or timing_pending(ws)
        or prior_pending(ws)
        or premortem_pending(ws)
        or tiers_pending(ws)
    )


def claim_words(key: str) -> str:
    """The exposure and the outcome of a claim key in plain words, without its direction."""
    parts = [p for p in re.split(r"\||->", key) if any(c.isalpha() for c in p)]
    return " and ".join(p.replace("+", " and ").replace("_", " ") for p in parts[:2])


def _runs(count: int) -> str:
    return f"{count} earlier run" + ("" if count == 1 else "s")


def not_fresh_note(ws: Workspace) -> str:
    """Which planned claims earlier runs on this dataset file already unsealed, with the number of
    runs and not their ids, in words for the lock question. Empty on a first run. It labels the
    plan and refuses nothing."""
    prior = Inputs(prior_unseals=ws.get("prior_unseals") or [])
    lines, chosen_after = [], []
    for h in hypotheses_of(ws):
        if earlier := prior.earlier_runs(h["claim_key"]):
            lines.append(f"{h['id']} ({claim_words(h['claim_key'])}): {_runs(earlier.count)}.")
        else:
            chosen_after.append(h["id"])
    if lines:
        lines.insert(
            0, "Not fresh: earlier runs already saw this result on this file. Hypotheses affected:"
        )
    if chosen_after and (own := own_earlier_runs(ws)):
        lines.append(
            f"Chosen after earlier results: {_runs(len(own))} of yours on this file unsealed "
            f"results on the same rows before {', '.join(chosen_after)} "
            f"{'was' if len(chosen_after) == 1 else 'were'} chosen, so "
            f"{'it is' if len(chosen_after) == 1 else 'they are'} exploratory too."
        )
    if unreadable := prior.earlier_runs(""):
        lines.append(
            f"{_runs(unreadable.count)} on this dataset file unsealed results whose claims could "
            "not be read, so any claim here may not be fresh."
        )
    return "\n".join(lines)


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


def plan_words(ws: Workspace) -> str:
    """The plan the researcher is asked to lock, in plain words: for each hypothesis its exposure
    and outcome, the variables adjusted for, the smallest effect that matters with where it comes
    from, the test level and the split of the rows. Nothing else of the plan is shown."""
    estimands = mapping(ws, "estimands")
    rules = mapping(ws, "decision_rules")
    dags = mapping(ws, "dags")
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


def open_problems(ws: Workspace) -> list[str]:
    """Each problem the plan still carries, in a sentence with what follows from it, in plain
    words and from state that code holds: a column left out of an adjustment at the researcher's
    request, units kept mixed, a hypothesis set aside, results already seen in an earlier run,
    and prior sight of the data that was not recorded."""
    lines = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        for name in sorted(programs.waived_of(ws, hid)):
            lines.append(
                f"{hid}: {name} is left out of the adjustment at your request. The estimate is "
                f"not adjusted for it, so {name} can still bias the result."
            )
        lines += covariates.lock_not_before_lines(ws, hid)
        lines += covariates.untested_problems(ws, hid)
        program = programs.current(ws, hid)
        if program is None:
            continue
        dumped = program.model_dump(mode="json")
        for u in programs.unit_limitations(ws, hid, dumped):
            if u["how"] != "excludes":
                lines.append(
                    f"{hid}: {u['column']} is recorded in more than one unit and the plan keeps "
                    "it. The estimate mixes the units, so its size is hard to read."
                )
        for b in programs.break_limitations(ws, hid, dumped):
            if b["how"] != "handled":
                lines.append(
                    f"{hid}: {b['column']} changes sharply where {b['by']} reaches "
                    f"{b['cut']:.0f}, which looks like a change of unit. Values on the two sides "
                    "may not be comparable."
                )
    lines += [
        f"{hid}: {UNCONFIRMED_NOTE}" for hid in adjusting_ids(ws) if not timing_of(ws, hid)[0]
    ]
    lines += capped_lines(ws)
    lines += [
        f"{line} It is not in the plan, so its question stays unanswered."
        for line in set_aside_words(ws)
    ]
    if not_fresh_note(ws):
        lines.append(
            "Earlier runs on this file already saw a result for a claim of this plan. The result "
            "is not a fresh test of that claim."
        )
    if prior_knowledge_of(ws).get("status") == "not_recorded":
        lines.append(
            "You did not say what you had already seen of the data. A reader cannot rule out "
            "that what you saw steered the plan."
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


#: The ids of the replies to the lock question that place the columns the answer rests on.
#: Each id is the word, a colon and the columns it places, comma separated, so a reader of the
#: question finds the columns in the reply itself.
ORDER_BEFORE, ORDER_AFTER = "order_before", "order_after"


def _order_id(word: str, columns: list[str]) -> str:
    return f"{word}:{','.join(columns)}"


#: The most column names a reply of the lock question lists.
_NAMED = 4


def open_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns of ``hid`` whose order with the exposure is a premise nobody ruled: every one,
    whatever a projection foresees, since a projection from the exploration rows is no test."""
    from logos_experiment_design import timing  # noqa: PLC0415

    # a column whose order stands on a ground code checked is a stated premise, not an open one
    done = timing.settled(ws, hid) | set(ledger.standing_orders(ws, hid))
    return [c for c in timing.impact_of(ws, hid) if c not in done]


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
    state, and the replies that settle it; empty when it turns on none."""
    lines = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        claim = outlook.foresee(ws, hid) or {}
        reasons = ledger.standing_orders(ws, hid)
        lines += [
            f"- {hid}: {c} came before the exposure: standing, stated by an agent and not "
            f"confirmed ({reasons.get(c, 'no reason recorded')})"
            for c in claim.get("assumes") or []
        ]
        lines += [
            f"- {hid}: when {c} was recorded: open, no record rules it; the answer under each "
            "order is locked, and the claim says whether they agree"
            for c in open_columns(ws, hid)
        ]
    if not lines:
        return ""
    return "\n".join(["The claim rests on these premises:", *lines, order_words(ws)])


def _names(columns: list[str]) -> tuple[str, str]:
    shown = ", ".join(columns[:_NAMED]) + (
        f" and {len(columns) - _NAMED} more" if len(columns) > _NAMED else ""
    )
    return shown, "was" if len(columns) == 1 else "were"


def lock_options(_args: Any) -> list[AskOption] | None:
    """The replies of the lock question when the plan rests on the order of columns nobody
    confirmed: lock as it is without knowing the orders, or place one column before the exposure
    or after it, one reply per column, so that an answer about one never places another. None
    keeps approve and reject."""
    columns, exposures = order_columns(current_workspace())
    if not columns:
        return None
    names, verb = _names(columns)
    exposure = " or ".join(exposures) or "the exposure"
    options = [
        AskOption(
            id=APPROVE,
            label=f"Lock it: I do not know when {names} {verb} recorded",
            description="The plan keeps this design. Its claim rests on orders nobody "
            "confirmed, and the plan says so. Type your sentence with this reply.",
        )
    ]
    # a question holds at most three replies: one column is asked at a time, the first still
    # open; the answer rebuilds the design and the next column is asked
    for column in columns[:1]:
        options += [
            AskOption(
                id=_order_id(ORDER_BEFORE, [column]),
                label=f"{column} was recorded before {exposure}",
                description="Nothing is locked yet: code records your answer for this column "
                "alone, the design is built again on it, and you are asked again.",
            ),
            AskOption(
                id=_order_id(ORDER_AFTER, [column]),
                label=f"{exposure} could have changed {column}",
                description="Nothing is locked yet: code records your answer for this column "
                "alone, the design stops adjusting for it, and you are asked again.",
            ),
        ]
    return options


def record_lock_option(ctx: RunContext, _args: Any, chosen: str) -> dict[str, Any] | None:
    """Record the researcher's order of the columns the lock question named, from their reply."""
    from logos_experiment_design.timing import BEFORE, CHANGED  # noqa: PLC0415
    from logos_experiment_design.tools.timing import record_order  # noqa: PLC0415

    head, _, named = chosen.partition(":")
    word = {ORDER_BEFORE: BEFORE, ORDER_AFTER: CHANGED}.get(head)
    columns = [c for c in named.split(",") if c]
    if word is None or not columns:
        return None
    found = record_order(ctx, current_workspace(), columns, word)
    return {
        **found,
        "next": "the researcher placed these columns; the order is recorded as theirs and the "
        "design is built again. Read the outlook, revise the plan if it no longer fits the "
        "question, then call lock_plan again",
    }


def order_words(ws: Workspace) -> str:
    """The sentence of the lock question that puts the order the answer rests on to the
    researcher; empty when the foreseen claim rests on no order nobody confirmed."""
    columns, exposures = order_columns(ws)
    if not columns:
        return ""
    names, verb = _names(columns)
    exposure = " or ".join(exposures) or "the exposure"
    return (
        f"If you know whether {names} {verb} recorded before {exposure}, pick the reply for one "
        "column; you are asked again for the others. If you do not, the first reply locks this "
        "design with these premises as stated."
    )


def workbench_question_words(ws: Workspace, explanation: str) -> str:
    """The question of a workbench lock: the design in words, as code reads the plan, then each
    choice of the agent with its reason, apart from what code decided and what the researcher
    answered, the hypotheses set aside, the agent's reading under its own name (a sentence of the
    agent is not a fact of the plan), the first answers, what was not done before the lock, the
    risks the reviewer raised, and the request for the teach-back sentence."""
    shown_elsewhere = {workbench.REVIEW_FINDING_OPEN}
    gaps = [g["text"] for g in workbench.gaps_of(ws) if g["kind"] not in shown_elsewhere]
    gaps += [
        f"{hid}: no first answer ({answer.get('reason')})"
        for hid, answer in (ws.get(workbench.FIRST_ANSWERS) or {}).items()
        if "estimate" not in answer
    ]
    reading = explanation.strip()
    chosen = choices.choice_lines(ws)
    foreseen = outlook.lines(ws)
    parts = [
        # the open decision leads: the foreseen claim, then each premise it rests on
        "\n".join(["What this plan is likely to conclude:", *foreseen]) if foreseen else "",
        premise_words(ws),
        plan_words(ws),
        "\n".join([AGENT_CHOICES, *[f"- {line}" for line in chosen]]) if chosen else "",
        "\n".join(considered_lines(ws)),
        "\n".join(own_question_lines(ws)),
        "\n".join(f"Set aside: {line}" for line in set_aside_words(ws)),
        "\n".join(power_lines(ws)),
        "\n".join([AGENT_READING, reading]) if reading else "",
        "\n".join(carried_lines(ws)),
        "\n".join(["Not done before the lock:", *[f"- {g}" for g in gaps]]) if gaps else "",
        "\n".join(capped_lines(ws)),
        "\n".join(risks.risk_lines(ws)),
        LOCK_NOTE,
        TEACH_BACK_ASK,
    ]
    return "\n\n".join(p for p in parts if p)


def lock_question_words(ws: Workspace, explanation: str = "") -> str:
    """The plan in words, the hypotheses it leaves out, the earlier-runs note when there is one,
    each open problem with what follows from it, and one recommendation."""
    if workbench.on(ws):
        return workbench_question_words(ws, explanation)
    aside = [f"Set aside: {line}" for line in set_aside_words(ws)]
    plan = "\n".join(
        part
        for part in (
            plan_words(ws),
            "\n".join(carried_lines(ws)),
            outcome_words(ws),
            preview_words(ws),
            *aside,
            not_fresh_note(ws),
        )
        if part
    )
    problems = open_problems(ws)
    if problems:
        advice = (
            "Lock only if you accept each problem above. To fix one first, answer no and type "
            "which."
        )
        listed = "\n".join(["Open problems:", *[f"- {p}" for p in problems], advice])
    else:
        listed = "Open problems: none found by the checks of this stage."
    return "\n".join(part for part in (plan, listed, LOCK_NOTE) if part)


def change_asked(named: list[str]) -> str:
    """Why an approving reply that names records of the plan locks nothing."""
    return (
        f"nothing is locked: the researcher's reply asks to change {', '.join(named)}. Their "
        "words are kept as an objection to each; choose each part again with its tool (the new "
        "record is theirs), then call lock_plan again, which asks them again"
    )


def _lock(ctx: RunContext, args: LockArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := lock_refusal(ws):
        return refuse(reason)
    said = answer_text()
    if said and (named := ledger.object_to(ws, said)):
        # a reply that approves and names a record to change is a change request, not a lock
        return refuse(change_asked(named))
    if workbench.on(ws):
        if not said:
            return refuse(TEACH_BACK_MISSING)
        put(ws, "teach_back", {"text": said, "by": LOCKED_BY}, Actor.agent)
        risks.record_gaps(ws)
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


def record_objection(_ctx: RunContext, _args: Any, text: str) -> dict[str, Any] | None:
    """Keep the researcher's typed reply as an objection to each record of the plan it names."""
    named = ledger.object_to(current_workspace(), text)
    if not named:
        return None
    return {
        "objected": named,
        "next": "the researcher objects to these records in their own words; choose each part "
        "again with its tool, and the record of the new choice is theirs",
    }


def lock_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "lock_plan",
                "Lock the plan once every other item is met. Code builds the figure slots, the "
                "renders and the paper rehearsal and checks them; then the lock pins the plan, "
                "the programs and the golden outputs. The researcher approves the call.",
                LockArgs,
                _lock,
                mutates=True,
            ),
            LOCK_PLAN,
            describe=lambda args: lock_question_words(
                current_workspace(), getattr(args, "explanation", "") or ""
            ),
            # in a workbench run, the replies that settle the order the answer rests on
            options=lambda args: lock_options(args) if workbench.on(current_workspace()) else None,
            on_option=record_lock_option,
            data=lock_records,
            on_words=record_objection,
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
