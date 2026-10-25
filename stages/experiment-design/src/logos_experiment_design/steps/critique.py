"""Critique & Refine: independent critics, then a bounded revision or reframe.

One pass of this step is either the critics (ending in CHECK, a queued revision, a reframe or
STOP) or the revision a previous pass queued. Edges: ``critique -> critique`` runs the queued
revision, ``critique -> understand`` reframes. The bound on both is the refinement allowance.
"""

import json

from logos_engine import RunContext, StepResult

from logos_experiment_design.steps.common import (
    HYPOTHESES_INPUT,
    agent,
    assume,
    deterministic_findings,
    index_plan,
    inputs,
    load,
    major_fix,
    with_replies,
    with_resources,
)
from logos_experiment_design.steps.dry_run import plan_dry_run
from logos_experiment_design.steps.guard import guarded
from logos_experiment_design.steps.revision import (
    changes_requested,
    open_revision,
    pending_revision,
    queue_revision,
    reframe,
    requeue_revision,
    revision_input_plan,
    run_revision,
    serving_researcher,
)
from logos_experiment_design.steps.routing import critic_options, route
from logos_experiment_design.workspace import Run, Workspaces, set_plan

_STOP_GAP = (
    "The critics left a MAJOR fix open and the refinement allowance does not cover a revision"
)


def _outputs(run: Run) -> dict[str, str]:
    return run.files(
        4,
        "methodologist_review.md",
        "skeptic_review.md",
        "revised_plan.md",
        "response.md",
        "plan_diff.md",
        "methodologist_rejoinder.md",
        "skeptic_rejoinder.md",
        "index.json",
    )


def _done(run: Run) -> StepResult:
    """Stage 4 is complete: hand the revised plan on, or settle a question the reviser asked."""
    store = run.store
    choice = json.loads(store.read(4, "route.json"))["choice"]
    if choice == "ASK_RESEARCHER":
        outputs = _outputs(run)
        assume(run, [load(store, 4, "revised_plan")])
        requeue_revision(run)
        return StepResult(outputs=outputs, next="critique")
    if store.state.plan_stage != 4 or store.state.plan_name != "revised_plan.md":
        set_plan(store, 4, "revised_plan.md")
    if choice == "STOP":
        store.update(stopped=True, review_complete=False)
        return StepResult(outputs=_outputs(run), review_complete=False, gaps=[_STOP_GAP])
    return StepResult(outputs=_outputs(run))


def _revise(run: Run, plan: str, objections: dict[str, str]) -> StepResult:
    """Run a revision now (a queued one, or a researcher's request) and its rejoinders."""
    if not run_revision(run, plan, objections):
        run.store.update(stage=5)
    return _done(run)


def _body(run: Run) -> StepResult:
    store = run.store
    open_revision(run)
    if run.stopped:
        return StepResult(review_complete=False)
    requested = changes_requested(store) or serving_researcher(run)
    if store.valid(4):
        return _done(run)
    pending = pending_revision(store)
    if pending:
        return _revise(run, pending["plan"], pending["objections"])
    store.update(stage=4)
    draft = revision_input_plan(store) if requested else store.read(3, "draft_plan.md")
    # Code checks (seeds, index) run on the draft too, so the first revision fixes them
    # instead of the final check finding them after the revision loop.
    early = (
        [*deterministic_findings(store, 3, "draft_plan.md"), *plan_dry_run(run, 3, "draft_plan.md")]
        if not requested and (store.path / "stage-03" / "index.json").is_file()
        else []
    )
    workspace = inputs(store, critic_round=True) | {
        "research_brief": store.read(2, "research_brief.md"),
        "plan": draft,
    }
    needed = with_replies(workspace, HYPOTHESES_INPUT, "plan", *with_resources(store, workspace))
    method = agent(run, "methodologist", 4, "methodologist_review", workspace, needed)
    skeptic = agent(run, "skeptic", 4, "skeptic_review", workspace, needed)
    options, forced = critic_options(run, method, skeptic, requested, early)
    chosen = route(run, options, [method, skeptic])
    objections = {"methodologist_review": method.markdown, "skeptic_review": skeptic.markdown}
    reviews = {
        "methodologist_review.md": method.markdown,
        "skeptic_review.md": skeptic.markdown,
    }
    if chosen == "ASK_RESEARCHER":
        assume(run, [method, skeptic])
        queue_revision(run, draft, objections, counts_as_refinement=False)
        return StepResult(outputs=reviews, next="critique")
    if chosen == "REFRAME":
        reframe(run, objections)
        return StepResult(outputs=reviews, next="understand")
    if chosen == "REVISE":
        if fixes := [f.model_dump() for f in early if major_fix(f)]:
            objections["deterministic_findings"] = json.dumps(fixes, ensure_ascii=False)
        queue_revision(run, draft, objections)
        if requested:
            # The researcher already decided: revise now instead of looping back.
            pending = pending_revision(store)
            return _revise(run, pending["plan"], pending["objections"])
        return StepResult(outputs=reviews, next="critique")
    store.write(
        4, "response.md", "No revision requested; objections accompany the fresh final check."
    )
    store.write(4, "revised_plan.md", draft)
    if draft == store.read(3, "draft_plan.md"):
        store.write(4, "index.json", store.read(3, "index.json"))
    else:
        # A requested change left unrevised: the index must match this plan.
        draft = index_plan(run, 4, draft)
        store.write(4, "revised_plan.md", draft)
    store.write(4, "route.json", json.dumps({"choice": chosen, "forced": forced}))
    store.complete(
        4,
        [(1, "hypothesis.md"), (2, "research_brief.md"), (3, "draft_plan.md")],
        [
            "methodologist_review.md",
            "methodologist_review.json",
            "skeptic_review.md",
            "skeptic_review.json",
            "response.md",
            "revised_plan.md",
            "route.json",
            "index.json",
        ],
    )
    set_plan(store, 4, "revised_plan.md")
    return _done(run)


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return guarded(spaces, ctx, _body)
