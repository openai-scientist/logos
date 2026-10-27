"""Design: the plan with protocol, measurements, analysis, seeds and compute."""

from logos_engine import RunContext, StepResult

from logos_experiment_design.agents.tools import MAX_SYSTEM_ANSWERS
from logos_experiment_design.data_card import DATA_CARD_SOURCE
from logos_experiment_design.steps.common import (
    HYPOTHESES_INPUT,
    agent,
    assume,
    index_plan,
    inputs,
    load,
    resource_notes,
    with_replies,
)
from logos_experiment_design.steps.guard import guarded
from logos_experiment_design.workspace import Run, Workspaces, set_plan


def _body(run: Run) -> StepResult:
    store = run.store
    if not store.valid(3):
        brief = load(store, 2, "research_brief")
        # A question settled by its default is answered in place: the designer reads the reply
        # and tries again (questions never block). Agents may not ask after MAX_SYSTEM_ANSWERS
        # defaults.
        for attempt in range(MAX_SYSTEM_ANSWERS + 1):
            store.update(stage=3)
            workspace = inputs(store) | {
                "research_brief": brief.markdown,
                "resources": store.read(3, "resources.md"),
            }
            designed = agent(
                run,
                "design",
                3,
                "draft_plan",
                workspace,
                with_replies(
                    workspace,
                    HYPOTHESES_INPUT,
                    "research_brief",
                    "resources",
                    *([DATA_CARD_SOURCE] if store.state.role == "analysis" else []),
                ),
            )
            asked = designed.needs_input and designed.question.strip()
            if not asked or attempt == MAX_SYSTEM_ANSWERS:
                break
            assume(run, [designed])
        document = resource_notes(store, designed.markdown)
        store.write(3, "draft_plan.md", document)
        index_plan(run, 3, document)
        store.complete(
            3,
            [(1, "hypothesis.md"), (2, "research_brief.md")],
            ["draft_plan.md", "draft_plan.json", "resources.json", "resources.md", "index.json"],
        )
        set_plan(store, 3, "draft_plan.md")
    return StepResult(outputs=run.files(3, "draft_plan.md", "index.json"))


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return guarded(spaces, ctx, _body)
