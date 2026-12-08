"""The prelude step that builds the design.

It lists the menu of families, has the model pick one for each hypothesis in a single call, builds
the design and the first answer of every hypothesis, and records, as named gaps, the parts of the
plan code does not make before the lock. The researcher's earlier answers to the same
timing and margin questions on this file then close their gaps without a question. A rerun finds
the mark of a finished build and does nothing."""

from __future__ import annotations

from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import ledger
from logos_experiment_design.timing import ranked_columns
from logos_experiment_design.workbench import build, families, state
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workbench.prompt import WORKBENCH_PROMPT

#: The parts code does not make before the lock: each gap names the tool that makes it, and the
#: agent judges whether it is worth it. A part the agent can make leaves the list while it holds
#: (``choices.DONE_WHEN``).
NOT_DONE = (
    ("robustness_not_done", "robustness", "robustness_not_done"),
    ("diagnosis_not_done", "design_diagnosis", "diagnosis_default"),
    ("forecasts_not_done", "forecasts", "forecasts_not_done"),
)


def prelude_workbench(ctx: RunContext, ws: Workspace) -> None:
    if ws.get(state.KEY) is not None:
        return
    chosen = families.choose(ctx, ws, WORKBENCH_PROMPT)
    build.build_all(ctx, ws, chosen)
    for kind, field, key in NOT_DONE:
        state.add_gap(ws, kind, field, say(key))
    # who chose each family: the agent's pick, or code where nobody chose or the pick did not adjust
    by_code = {
        g["field"]: g["text"]
        for g in state.stored_gaps(ws)
        if g["kind"] in (state.FAMILY_NOT_CHOSEN, state.FAMILY_REPLACED)
    }
    reasons = ws.get(families.REASONS) or {}
    chosen_by = {
        hid: {"by": "code", "words": by_code[hid]}
        if hid in by_code
        else {"by": "agent", "words": reasons.get(hid, "")}
        for hid in chosen
    }
    ws.put(state.KEY, {"families": chosen, "chosen_by": chosen_by}, Actor.code)
    # the family of each design is the pick once it is stored
    ledger.sync_all(ws)
    # the researcher's earlier orders on this file, in this run or an earlier one: used, and named
    # in the lock question, instead of lost or asked again; their margin and comparison are
    # records of the ledger from the start
    from logos_experiment_design.tools.timing import carry_timing  # noqa: PLC0415

    if not carry_timing(ctx, ws):
        _note_open_timing(ws)


#: How many open columns the timing gap names before it counts the rest.
_NAMED = 8


def _note_open_timing(ws: Workspace) -> None:
    """The timing gap names only what the records of the run leave unplaced: a column the
    researcher already placed (in the hypothesis stage or an earlier run) is not "not asked", and
    with none left there is no gap."""
    open_ = [item.column for item in ranked_columns(ws)]
    if not open_:
        return
    more = f" and {len(open_) - _NAMED} more" if len(open_) > _NAMED else ""
    columns = ", ".join(open_[:_NAMED]) + more
    state.add_gap(ws, state.TIMING_NOT_ASKED, "timing", say("timing_not_asked", columns=columns))
