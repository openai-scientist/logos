"""The prelude step of a workbench run: nothing in any other mode.

It lists the menu of families, has the model pick one for each hypothesis in a single call, builds
the design and the first answer of every hypothesis, and records, as named gaps, the parts of the
plan the workbench does not make before the lock. A rerun finds the mark of a finished build and
does nothing."""

from __future__ import annotations

from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace

from logos_experiment_design.workbench import build, families, state
from logos_experiment_design.workbench.prompt import WORKBENCH_PROMPT

#: The parts the contract of the repair mode makes before the lock and the workbench does not.
NOT_DONE = (
    (
        "robustness_not_done",
        "robustness",
        "code added its comparison designs to each plan (the same design with no adjustment, "
        "with every column that may adjust, and with a column of unconfirmed timing moved); no "
        "negative control and no comparison of the agent's own was made before the lock",
    ),
    (
        "diagnosis_not_done",
        "design_diagnosis",
        "the diagnosis is light: the twin and the golden output exist, and power, false positives, "
        "coverage and bias were not measured",
    ),
    (
        "premortem_not_done",
        "premortem",
        "the researcher was not asked what could explain a result opposite to the prediction",
    ),
    (
        "tiers_not_done",
        "tiers",
        "the covariate set was not locked in a tier and no rehearsal on a shuffled exposure "
        "was run",
    ),
    (
        "forecasts_not_done",
        "forecasts",
        "no forecast of the verdicts was recorded before the lock",
    ),
)


def prelude_workbench(ctx: RunContext, ws: Workspace) -> None:
    if getattr(ctx.settings, "mode", "repair") != "workbench" or ws.get(state.KEY) is not None:
        return
    chosen = families.choose(ctx, ws, WORKBENCH_PROMPT)
    build.build_all(ctx, ws, chosen)
    for kind, field, text in NOT_DONE:
        state.add_gap(ws, kind, field, f"{field}: {text}")
    state.add_gap(
        ws,
        state.TIMING_NOT_ASKED,
        "timing",
        "timing: the researcher was not asked which columns came before the exposure, so the "
        "design adjusts only for the columns the timeline already places before it",
    )
    ws.put(state.KEY, {"on": True, "families": chosen}, Actor.code)
