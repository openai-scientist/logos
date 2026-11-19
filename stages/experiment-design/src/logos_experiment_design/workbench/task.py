"""The task of the workbench agent, and what is still open in the design, said all at once.

Code builds a complete first design for every hypothesis, so the one red item of a workbench run
is the lock. Its repair words ("repair contract item lock") made the lock the task and the lock's
refusals the order of the work. The lock item states its own task instead: judge and improve the
design with the researcher, then ask them to lock it. The task names what the agent is expected to
weigh and everything still open, as information, so the agent plans its own order; an open gap is
a limit the plan states, not a defect to remove."""

from __future__ import annotations

from logos_engine.harness import Workspace

from logos_experiment_design.workbench import choices
from logos_experiment_design.workbench import state as workbench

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
- the form of the exposure: a level code read as a number is one slope per level.
An open gap is a limit the plan states, not a defect to remove: act on the ones worth it and say \
why you leave the others. When a part stays as code built it after you weighed another, record \
that with keep_design. When a decision is the researcher's and no tool of yours asks it, put your \
own question with ask_researcher; a stage has few of them. If your tools cannot finish, call \
cannot_repair with the reason, then finish."""


def still_open(ws: Workspace) -> dict[str, str]:
    """What can still be put right before the lock, by name: a question nobody put to the
    researcher, a design that gave no answer on real rows, a population the question names and no
    design reads. It informs and orders nothing."""
    found = {}
    if any(g["kind"] == workbench.TIMING_NOT_ASKED for g in workbench.gaps_of(ws)):
        found["timing"] = (
            "nobody asked which columns came before the exposure, so the design adjusts for none "
            "of the columns whose timing is open (confirm_timing asks)"
        )
    known = ws.get(workbench.MARGIN_NOT_KNOWN) or []
    for gap in workbench.gaps_of(ws):
        if gap["kind"] == "sesoi_not_set" and gap["field"] not in known:
            found[f"margin {gap['field']}"] = (
                f"nobody asked the smallest effect that matters for {gap['field']}, so its result "
                "will say a direction only and no power is measured (ask_margin asks)"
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
    return found


def unmeasured_words(ws: Workspace) -> str:
    """Why lock_plan cannot ask yet in a workbench run: the power of a design to lock is not
    measured. Empty when every one is."""
    from logos_experiment_design.workbench import build  # noqa: PLC0415

    if not (pending := build.unmeasured(ws)):
        return ""
    return (
        f"the power of {', '.join(pending)} at the stated smallest effect is not measured yet, and "
        "the lock question shows it with the label it allows: call measure_power (it takes "
        "minutes for each design), then lock_plan"
    )


def open_lines(ws: Workspace) -> list[str]:
    """Everything still open in the design, at once: what can still be put right, what lock_plan
    waits for, and each gap of the design, which the plan states as a limit."""
    lines = [f"- can still be put right: {text}" for _, text in sorted(still_open(ws).items())]
    if waits := unmeasured_words(ws):
        lines.append(f"- lock_plan waits for this: {waits}")
    gaps = [f"- {g['kind']} at {g['field']}: {g['text']}" for g in workbench.gaps_of(ws)]
    lines += gaps[:_SHOWN]
    if len(gaps) > _SHOWN:
        lines.append(f"- and {len(gaps) - _SHOWN} more gaps in the object 'workbench_gaps'")
    return lines


def lock_task(ws: Workspace) -> str:
    """The task of the lock in a workbench run: what to judge, then what is open now. Empty in
    any other run, where the lock keeps the repair words of every item."""
    if not workbench.on(ws):
        return ""
    lines = open_lines(ws)
    return TASK + "\nWhat is open now:\n" + ("\n".join(lines) if lines else "- nothing") + "\n"
