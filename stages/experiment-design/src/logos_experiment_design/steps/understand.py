"""Understand: snapshot the input verbatim, frame the question, assume what nobody answers."""

import json

from logos_engine import RunContext, StepResult

from logos_experiment_design.agents.tools import MAX_SYSTEM_ANSWERS
from logos_experiment_design.contracts import AgentOutput
from logos_experiment_design.steps.common import (
    HYPOTHESES_INPUT,
    agent,
    assume,
    inputs,
    load,
    with_replies,
)
from logos_experiment_design.steps.guard import guarded
from logos_experiment_design.steps.revision import reframe_inputs
from logos_experiment_design.steps.routing import route
from logos_experiment_design.workspace import Run, Workspaces


def _frame(run: Run) -> AgentOutput:
    store = run.store
    if store.valid(2):
        return load(store, 2, "research_brief")
    store.update(stage=2)
    workspace = inputs(store) | reframe_inputs(store)
    required = with_replies(
        workspace,
        HYPOTHESES_INPUT,
        *(["reframe_objections"] if "reframe_objections" in workspace else []),
    )
    output = agent(run, "framing", 2, "research_brief", workspace, required)
    # Framing never stops a run: an untestable hypothesis becomes a finding downstream.
    chosen = route(run, ["ASK_RESEARCHER"] if output.needs_input else ["DESIGN"], [output])
    store.write(2, "route.json", json.dumps({"choice": chosen}))
    store.complete(
        2, [(1, "hypothesis.md")], ["research_brief.md", "research_brief.json", "route.json"]
    )
    return output


def _body(run: Run) -> StepResult:
    store = run.store
    # A question settled by its default restarts framing with the reply (questions never block).
    # Agents may not ask again after MAX_SYSTEM_ANSWERS defaults, so this ends.
    for attempt in range(MAX_SYSTEM_ANSWERS + 1):
        brief = _frame(run)
        asked = json.loads(store.read(2, "route.json"))["choice"] == "ASK_RESEARCHER"
        if not asked or attempt == MAX_SYSTEM_ANSWERS:
            break
        assume(run, [brief])
        store.archive_from(2)
    return StepResult(
        outputs={
            "sources.json": (store.path / "sources.json").read_text(encoding="utf-8"),
            **run.files(1, "hypothesis.md"),
            **run.files(2, "research_brief.md"),
        }
    )


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return guarded(spaces, ctx, _body, create=True)
