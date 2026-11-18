"""lock_plan: pin the plan, its programs and golden outputs. Only the researcher locks."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from logos_contract import Inputs
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, answer_text, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import covariates, items, programs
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
from logos_experiment_design.workbench import choices, risks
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
#: The call runs only when the researcher approved it, so the approving actor is the researcher.
LOCKED_BY = "researcher"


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


def _first_answer_lines(ws: Workspace) -> list[str]:
    lines = []
    rules = mapping(ws, "decision_rules")
    for hid, answer in (ws.get(workbench.FIRST_ANSWERS) or {}).items():
        if "estimate" in answer:
            lines.append(
                f"{hid}: first answer on the exploration rows ({answer['metric']} "
                f"{answer['estimate']:.4g}, interval {answer['ci_low']:.4g} to "
                f"{answer['ci_high']:.4g}, {answer['n_used']} rows). It is exploration, not a test."
            )
            margin = (rules.get(hid) or {}).get("sesoi")
            inside = margin and -margin < answer["ci_low"] and answer["ci_high"] < margin
            if inside and (rules.get(hid) or {}).get("direction") != "≈ 0":
                # the consequence of the margin, while the researcher can still change it
                lines.append(
                    f"{hid}: that whole interval lies inside the margin of {margin:.4g}. If the "
                    "confirmation rows agree, the result will read as smaller than what matters, "
                    "whether or not it differs from zero. The margin is yours: change it before "
                    "the lock if an effect of this size would matter to you."
                )
        else:
            lines.append(f"{hid}: no first answer ({answer.get('reason')}).")
        tried = (ws.get(workbench.TRIED) or {}).get(hid)
        lines += [f"{hid}: {line}" for line in tried_lines(tried)]
    return lines


def tried_lines(tried: list[dict[str, Any]] | None) -> list[str]:
    """One sentence per design tried on the exploration rows beside the design of the plan."""
    lines = []
    for entry in tried or []:
        what = (
            f"adjusting only for {', '.join(entry['covariates'])}"
            if entry["covariates"]
            else "with no adjustment"
        )
        if "estimate" in entry:
            lines.append(
                f"the same design {what} gives {entry['estimate']:.4g} (interval "
                f"{entry['ci_low']:.4g} to {entry['ci_high']:.4g}) on the exploration rows. The "
                "plan keeps its own adjustment; the gap between the two is what adjusting changes."
            )
        else:
            lines.append(f"the same design {what} gave no answer ({entry.get('reason')}).")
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


def workbench_question_words(ws: Workspace, explanation: str) -> str:
    """The question of a workbench lock: the design in words, as code reads the plan, then each
    choice of the agent with its reason, apart from what code decided and what the researcher
    answered, the hypotheses set aside, the agent's reading under its own name (a sentence of the
    agent is not a fact of the plan), the first answers, what was not done before the lock, the
    risks the reviewer raised, and the request for the teach-back sentence."""
    shown_elsewhere = {workbench.REVIEW_FINDING_OPEN, choices.ADJUSTMENT_CHOSEN}
    gaps = [g["text"] for g in workbench.gaps_of(ws) if g["kind"] not in shown_elsewhere]
    reading = explanation.strip()
    chosen = choices.choice_lines(ws)
    parts = [
        plan_words(ws),
        "\n".join([AGENT_CHOICES, *[f"- {line}" for line in chosen]]) if chosen else "",
        "\n".join(considered_lines(ws)),
        "\n".join(own_question_lines(ws)),
        "\n".join(f"Set aside: {line}" for line in set_aside_words(ws)),
        "\n".join(power_lines(ws)),
        "\n".join([AGENT_READING, reading]) if reading else "",
        "\n".join(carried_lines(ws)),
        "\n".join(_first_answer_lines(ws)),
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


def _lock(ctx: RunContext, args: LockArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := lock_refusal(ws):
        return refuse(reason)
    if workbench.on(ws):
        said = answer_text()
        if not said:
            return refuse(TEACH_BACK_MISSING)
        put(ws, "teach_back", {"text": said, "by": LOCKED_BY}, Actor.agent)
        risks.record_gaps(ws)
    plan = assemble(ws)
    lock = lock_for(ws, plan, LOCKED_BY, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    put(ws, "lock_renders", items.render_hashes(ws), Actor.code)
    put(ws, "lock", lock.model_dump(mode="json"), Actor.agent)
    return {"ok": True, "spec_hash": lock.spec_hash}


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
        )
    ]
