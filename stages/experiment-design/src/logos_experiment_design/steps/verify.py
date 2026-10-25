"""Verify: a fresh final check of the current plan against sources, answers and objections.

Edges: ``verify -> critique`` (a revision, or the researcher's change request from the final
gate) and ``verify -> understand`` (reframe). The bound is the refinement allowance.
"""

import json

from logos_engine import RunContext, StepResult

from logos_experiment_design.contracts import AgentOutput, WorkflowError
from logos_experiment_design.publication.findings import deliver_review
from logos_experiment_design.steps.common import (
    HYPOTHESES_INPUT,
    agent,
    assume,
    deterministic_findings,
    inputs,
    load,
    merge_deterministic,
    metadata,
    plan_text,
    with_replies,
    with_resources,
)
from logos_experiment_design.steps.dry_run import plan_dry_run
from logos_experiment_design.steps.guard import guarded
from logos_experiment_design.steps.revision import (
    pending_revision,
    plan_diff,
    queue_revision,
    reframe,
    revision_input_plan,
    run_revision,
)
from logos_experiment_design.steps.routing import (
    final_options,
    final_review_names,
    maintained,
    previous_final,
    route,
)
from logos_experiment_design.workflow.convergence import (
    converge_final,
    previous_majors,
    severity_adjustments,
)
from logos_experiment_design.workspace import Run, Workspaces, set_plan

_STOP_GAP = (
    "The final check left a MAJOR fix open and the refinement allowance does not cover a revision"
)


def _final_check(run: Run) -> AgentOutput:
    """Independent of the critics: it reads the plan, the brief and the resources only. Code
    brings the critics' open findings back (``converge_final`` and the held rejoinders)."""
    store = run.store
    store.update(stage=5)
    workspace = inputs(store) | {
        "research_brief": store.read(2, "research_brief.md"),
        "plan": plan_text(store),
    }
    resources = with_resources(store, workspace)
    deterministic = [
        *deterministic_findings(store),
        *plan_dry_run(run, store.state.plan_stage, store.state.plan_name),
    ]
    text = json.dumps([f.model_dump() for f in deterministic], ensure_ascii=False)
    store.write(5, "deterministic_findings.json", text)
    earlier = previous_final(store)
    prior = previous_majors(earlier[0]) if earlier else []
    convergent = []
    if earlier:
        workspace["previous_final_findings"] = json.dumps(prior, ensure_ascii=False, indent=2)
        workspace["plan_diff_since_last_final"] = plan_diff(earlier[1], workspace["plan"])
        store.write(5, "previous_final_findings.json", workspace["previous_final_findings"])
        store.write(5, "plan_diff_since_last_final.md", workspace["plan_diff_since_last_final"])
        convergent = ["previous_final_findings", "plan_diff_since_last_final"]
    needed = with_replies(
        workspace,
        HYPOTHESES_INPUT,
        "research_brief",
        "plan",
        *resources,
        *convergent,
    )
    final = agent(run, "final_check", 5, "final_review", workspace, needed)
    # A check that ran out of budget resolved nothing; do not reopen old findings.
    if earlier and not any(f.id == "review-incomplete" for f in final.findings):
        converge_final(final, prior, earlier[1], workspace["plan"])
    if adjustments := severity_adjustments(final):
        store.write(5, "final_review.md", final.markdown.rstrip() + adjustments)
    final.findings = merge_deterministic(final.findings, deterministic)
    store.write(5, "final_review.json", metadata(final))
    return final


def _decide(run: Run, review_names: list[str]) -> AgentOutput:
    """The final check and its route, written as stage 5 (or read back when it is complete)."""
    store = run.store
    if store.valid(5):
        return load(store, 5, "final_review")
    final = _final_check(run)
    held = maintained(store, review_names)
    options, forced = final_options(run, final, held)
    chosen = route(run, options, [final, *held])
    store.write(5, "route.json", json.dumps({"choice": chosen, "forced": forced}))
    store.complete(
        5,
        [(1, "hypothesis.md"), (2, "research_brief.md"), (4, "revised_plan.md")]
        + [(4, name + ".md") for name in review_names],
        ["final_review.md", "final_review.json", "route.json", "deterministic_findings.json"]
        + [
            name
            for name in ("previous_final_findings.json", "plan_diff_since_last_final.md")
            if (store.path / "stage-05" / name).is_file()
        ],
    )
    return final


def finish(run: Run, *, review_complete: bool, gaps: list[str] | None = None) -> StepResult:
    """The plan the final gate shows, the final review, and the findings of this review."""
    store = run.store
    outputs = {"exp_plan_draft.md": plan_text(store), **run.files(5, "final_review.md")}
    deliver_review(run.ctx, store, outputs["exp_plan_draft.md"])
    return StepResult(outputs=outputs, review_complete=review_complete, gaps=gaps or [])


def _body(run: Run) -> StepResult:
    store = run.store
    if run.stopped:
        return finish(run, review_complete=False)
    if not store.valid(4):
        # The runner declined the back edge that would have run the queued revision.
        pending = pending_revision(store)
        if pending is None:
            raise WorkflowError("No revised plan exists to check")
        run_revision(run, pending["plan"], pending["objections"])
    if store.state.plan_stage != 4 or store.state.plan_name != "revised_plan.md":
        set_plan(store, 4, "revised_plan.md")
    review_names = final_review_names(store)
    final = _decide(run, review_names)
    chosen = json.loads(store.read(5, "route.json"))["choice"]
    objections = {
        "methodologist_review": store.read(4, "methodologist_review.md"),
        "skeptic_review": store.read(4, "skeptic_review.md"),
        "final_objections": final.markdown,
    }
    outputs = run.files(5, "final_review.md")
    if chosen == "ASK_RESEARCHER":
        assume(run, [final])
        queue_revision(run, plan_text(store), objections, counts_as_refinement=False)
        return StepResult(outputs=outputs, next="critique")
    if chosen == "REFRAME":
        reframe(run, objections)
        return StepResult(outputs=outputs, next="understand")
    if chosen == "REVISE":
        queue_revision(run, revision_input_plan(store), objections)
        return StepResult(outputs=outputs, next="critique")
    if chosen == "STOP":
        store.update(stopped=True, review_complete=False)
        return finish(run, review_complete=False, gaps=[_STOP_GAP])
    store.update(stage=6, review_complete=True)
    return finish(run, review_complete=True)


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return guarded(spaces, ctx, _body)
