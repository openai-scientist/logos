"""The task of the workbench agent, and what is still open in the design, said all at once.

Code builds a complete first design for every hypothesis, so the one red item of a run is the
lock. Its repair words ("repair contract item lock") made the lock the task and the lock's
refusals the order of the work. The lock item states its own task instead: judge and improve the
design with the researcher, then ask them to lock it. The task names what the agent is expected to
weigh and everything still open, as information, so the agent plans its own order; an open gap is
a limit the plan states, not a defect to remove."""

from __future__ import annotations

from logos_contract.handoff_decisions import MARGIN
from logos_engine import carried
from logos_engine.decisions import researcher_answer
from logos_engine.harness import Workspace

from logos_experiment_design import ledger
from logos_experiment_design.workbench import choices, context, facts
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workspace import chosen_of, exploring, mapping

#: The most gap lines a task shows; the object "workbench_gaps" holds them all.
_SHOWN = 12

TASK = """\
Judge and improve the design of this plan with the researcher, then ask them to lock it. Code \
built a complete first design for every hypothesis; the lock is the end of this work, not its \
task, and lock_plan only asks the researcher, who decides.
Weigh, for each hypothesis, and act where it helps this question:
- who the result speaks for: the rows it reads against the people the question names;
- what the design adjusts for and why, and what stays unadjusted;
- what could explain the relation instead: a negative control, a comparison design of your own;
- what would show the design is wrong;
- the form of the exposure: a level code read as a number is one slope per level;
- the smallest effect that matters: propose it for every hypothesis with set_margin.
An open gap is a limit the plan states, not a defect to remove: act on the ones worth it and say \
why you leave the others. When a part stays as code built it after you weighed another, record \
that with keep_design. When a decision is the researcher's and no tool of yours asks it, put your \
own question with ask_researcher. If your tools cannot finish, call \
cannot_repair with the reason, then finish."""


def still_open(ws: Workspace) -> dict[str, str]:
    """What can still be put right before the lock, by name: a question nobody put to the
    researcher, a design that gave no answer on real rows, a population the question names and no
    design reads, a power not measured. It informs and orders nothing. The first round
    leaves its questions to the next one and measures no power for a test, so only a design that
    gave no first answer is named."""
    found = _open(ws)
    if exploring(ws):
        return {
            k: v for k, v in found.items() if k.startswith(("first answer", "margin", "timing"))
        }
    return found


def _open(ws: Workspace) -> dict[str, str]:
    found = {}
    if any(g["kind"] == workbench.TIMING_NOT_ASKED for g in workbench.gaps_of(ws)):
        found["timing"] = (
            "nobody asked which columns came before the exposure, so the design adjusts for none "
            "of the columns whose timing is open (confirm_timing asks)"
        )
    held = ledger.records(ws)
    for gap in workbench.gaps_of(ws):
        # a margin the researcher said they do not know is an answer: it is not asked again
        if gap["kind"] == "sesoi_not_set" and not researcher_answer(held, MARGIN, gap["field"]):
            hid = gap["field"]
            if hid in (ws.get(workbench.PENDING_MARGINS) or []):
                found[f"margin {hid}"] = f"the threshold question for {hid} has no answer yet"
            else:
                found[f"margin {hid}"] = (
                    f"no smallest effect that matters is set for {hid} (set_margin proposes it)"
                )
        if gap["kind"] == "population_not_filtered" and (
            unmet := choices.not_filtered(ws, gap["field"])
        ):
            found[f"population {gap['field']}"] = (
                f"for {gap['field']} "
                + "; ".join(choices.every_row_words(r) for r in unmet)
                + " (set_population chooses the rows; the plan says it when nobody does)"
            )
        if gap["kind"] == workbench.FIRST_ANSWER_NOT_COMPUTED:
            found[f"first answer {gap['field']}"] = (
                f"the design of {gap['field']} gave no answer on the exploration rows, so its "
                "confirmation run is likely to fail too and the test would be spent with no "
                "result (the gap says what makes it compute; set_adjustment or change_family "
                "changes the design)"
            )
    if waits := unmeasured_words(ws):
        found["power"] = waits
    return found


def unmeasured_words(ws: Workspace) -> str:
    """What lock_plan reminds the agent of once: the power of a design to lock is not measured,
    so its label stays exploratory. Empty when every one is."""
    from logos_experiment_design.workbench import build  # noqa: PLC0415

    if not (pending := build.unmeasured(ws)):
        return ""
    return (
        f"the power of {', '.join(pending)} at the stated smallest effect is not measured yet, so "
        "the label stays exploratory; measure_power measures it (it takes minutes for each "
        "design) and the lock question then shows the label it allows"
    )


def open_lines(ws: Workspace) -> list[str]:
    """Everything still open in the design, at once: what can still be put right, and each gap of
    the design, which the plan states as a limit."""
    lines = [f"- can still be put right: {text}" for _, text in sorted(still_open(ws).items())]
    gaps = [f"- {workbench.gap_line(g)}" for g in workbench.gaps_of(ws)]
    if chosen_of(ws):
        # the chosen findings set the designs: a gap whose repair is a new design would be a fork
        # made after the exploration estimates, so it stays a limit the plan states
        if gaps:
            lines.append(
                f"- {len(gaps)} gaps of the design, which the plan states as limits (the object "
                "'workbench_gaps' lists them); none is a design to add in this round"
            )
        return lines
    lines += gaps[:_SHOWN]
    if len(gaps) > _SHOWN:
        lines.append(f"- and {len(gaps) - _SHOWN} more gaps in the object 'workbench_gaps'")
    return lines


EXPLORE_TASK = """\
This is the first experiment brief: the researcher approves a direction, and nothing is confirmed. \
Use the facts above to choose an analysis that estimates the quantity in the question and \
distinguishes the main rival explanations. The initial programs are proposals. When adjustment \
changes the answer, compare the candidate causes on the same eligible rows where possible. \
Use timing and measurement to distinguish common causes from consequences, and carry material \
uncertainties about support or coding into the design. Explain what would settle an open rival.

Use the records to propose a grounded direction. Propose the smallest effect that matters of \
every hypothesis yourself with set_margin, before any estimate is shared; ask the researcher only \
a fact you cannot know that would change the analysis. Explain the design and its strongest limit \
before asking the researcher to lock. If the design is ready, you can finish and code puts the \
lock question. If it cannot be built, call cannot_repair with the reason, then finish."""


DESIGN_TASK = """\
Design the analysis that best tells each hypothesis apart from its open rivals, given this data, \
the researcher's own words and the limits of the dataset. Code built a first design: its \
adjustment set, forks and family are proposals. For each one, accept it, change it or drop it, and \
state the reason (set_adjustment, try_adjustment, set_fork, change_family, set_population, \
set_negative_control, add_rival and your other design tools). Start from what the researcher \
stated in earlier stages, which you can read: the objects 'hypotheses', 'hypothesis_variables', \
'prior_knowledge', 'timing' and 'variables' hold their words about which columns come before the \
exposure and what each column is. A column they placed before the exposure is a candidate \
adjuster even when its timing is not confirmed; say why you adjust for it or leave it out. For \
each open rival, say which design choice answers it, or that none can, and what that leaves \
unsettled. Answer each review challenge with a change to the design or a reasoned keep \
(keep_design records a keep). When a choice is the researcher's and no tool of yours asks it, put \
your own question with ask_researcher. The researcher locks: lock_plan only asks them. Finish by \
saying what you decided and why. If your tools cannot finish, call cannot_repair with the reason, \
then finish."""


CONFIRM_TASK = """\
This is the confirmation round. The researcher chose findings from the directions tried on the \
exploration rows, and the plan holds each one as its confirmatory test, with the method its node \
ran. That choice sets the designs: do not redesign a test or add a direction, because a design \
made after seeing the exploration estimates is a forking path. The work is short. Settle what \
can still be put right below, each with the tool its line names. A hypothesis with no smallest \
effect that matters gets one from set_margin, proposed from the scale of the outcome, the \
convention of the field or the literature, never from an estimate; the researcher reads and \
changes it at the lock. Then call lock_plan with two or three plain sentences: which tests run \
on the sealed confirmation rows, and the strongest limit of each. Reading the objects again does \
not move the plan: once nothing below can be put right, call lock_plan. The researcher locks, \
and lock_plan only asks them. If your tools cannot finish, call cannot_repair with the reason, \
then finish."""


def lock_task(ws: Workspace) -> str:
    """The task of the lock: what to judge, then what is open now. The confirmation round's
    designs are set by the findings the researcher chose, so its task is to check and lock them,
    not the judge-and-improve list of a design still being built."""
    lines = open_lines(ws)
    if exploring(ws):
        task = EXPLORE_TASK
    elif chosen_of(ws):
        task = CONFIRM_TASK
    else:
        task = DESIGN_TASK if ws.get("design_outcome_task") else TASK
    open_now = "\n".join(lines) if lines else "- nothing"
    return (
        carried.block(mapping(ws, "snapshot"), ws.ctx.language)
        + facts.head(ws)
        + context.head(ws)
        + task
        + "\nWhat is open now:\n"
        + open_now
        + "\n"
    )
