"""Lock: freeze the exact plan bytes with their hash and publish.

The final gate (light) sits before this step. Publication copies the reviewed Markdown
unchanged; status, approval and gaps travel in the publication metadata, never in the plan.
"""

import hashlib
import json

from logos_engine import RunContext, StepError, StepResult

from logos_experiment_design.contracts import WorkflowError
from logos_experiment_design.publication.plan import assumptions, assumptions_header, publish
from logos_experiment_design.steps.common import plan_text
from logos_experiment_design.steps.guard import guarded
from logos_experiment_design.workspace import Run, Workspaces, keep_best_plan


def _open_evidence(run: Run) -> str:
    """Limitations section for MAJOR findings that only evidence or a lookup can resolve."""
    from logos_experiment_design.steps.common import load
    from logos_experiment_design.steps.routing import final_review_names, maintained

    store = run.store
    outputs = [load(store, 5, "final_review"), *maintained(store, final_review_names(store))]
    items = [
        f"- {f.issue}"
        for o in outputs
        for f in o.findings
        if f.severity == "MAJOR" and f.kind == "needs_evidence"
    ]
    if not items:
        return ""
    return "\n\n## Limitations (open, need evidence)\n" + "\n".join(items) + "\n"


def _present(run: Run) -> None:
    """Stage 6: the exact current plan with the review state, for the researcher's record."""
    store = run.store
    notes = assumptions_header(assumptions(store))
    replies = [e["data"] for e in store.events() if e["kind"] == "researcher.response"]
    store.update(stage=6)
    store.write(
        6,
        "researcher_review.md",
        "Scientific review: reviewed complete. Researcher acceptance: pending.\n"
        + (notes + "\n" if notes else "")
        + "\n"
        + plan_text(store)
        + _open_evidence(run),
    )
    store.write(
        6,
        "decisions.jsonl",
        "".join(json.dumps(reply, ensure_ascii=False) + "\n" for reply in replies),
    )
    store.complete(6, [(4, "revised_plan.md"), (5, "final_review.md")], ["researcher_review.md"])


def _body(run: Run) -> StepResult:
    store = run.store
    if not keep_best_plan(store):
        raise WorkflowError("No plan exists to lock")
    reviewed = bool(store.state.review_complete and store.valid(5) and not run.stopped)
    if reviewed and not store.valid(6):
        _present(run)
    store.update(stage=7)
    if not store.valid(7):
        publish(store, allow_incomplete=not reviewed)
    published = (store.path / "stage-07" / "exp_plan.md").read_bytes()
    if hashlib.sha256(published).hexdigest() != store.state.plan_hash and reviewed:
        raise StepError("PLAN_CHANGED", "the published plan differs from the reviewed plan")
    outputs: dict[str, bytes | str] = {
        "exp_plan.md": published,
        "lock.json": {
            "plan_sha256": hashlib.sha256(published).hexdigest(),
            "reviewed_plan_sha256": store.state.plan_hash,
            "review_complete": reviewed,
        },
    }
    for name in ("experiment_index.json", "publication.json"):
        path = store.path / "stage-07" / name
        if path.is_file():
            outputs[name] = path.read_bytes()
    return StepResult(outputs=outputs, review_complete=reviewed)


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return guarded(spaces, ctx, _body)
