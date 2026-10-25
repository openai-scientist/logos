"""Revision and reframe: the two ways a review sends the plan back."""

import difflib
import hashlib
import json

from logos_engine import StepError

from logos_experiment_design.contracts import AgentOutput, WorkflowError
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.publication.findings import deliver_revision
from logos_experiment_design.steps.common import (
    CRITICS,
    HYPOTHESES_INPUT,
    agent,
    index_plan,
    inputs,
    plan_text,
    record_reply,
    resource_notes,
    with_replies,
    with_resources,
)
from logos_experiment_design.workspace import Run, keep_best_plan, set_plan


def changes_requested(store: RunStore) -> bool:
    """True while the latest researcher change request is the one this attempt is serving."""
    replies = [e["data"] for e in store.events() if e["kind"] == "researcher.response"]
    return bool(
        replies
        and replies[-1]["action"] == "REQUEST_CHANGES"
        and replies[-1]["revision"] + 1 == store.state.attempt
    )


def pending_revision(store: RunStore) -> dict | None:
    """The revision queued by the previous attempt and not yet completed."""
    recorded = [e["data"] for e in store.events() if e["kind"] == "revision.pending"]
    if recorded and recorded[-1]["attempt"] + 1 == store.state.attempt:
        return recorded[-1]
    return None


def revision_input_plan(store: RunStore) -> str:
    if store.state.plan_stage is not None:
        return plan_text(store)
    requests = [
        e["data"]
        for e in store.events()
        if e["kind"] == "researcher.response" and e["data"].get("action") == "REQUEST_CHANGES"
    ]
    if not requests:
        return store.read(3, "draft_plan.md")
    request = requests[-1]
    previous = store.path / "attempts" / str(request["revision"]) / "stage-04" / "revised_plan.md"
    old_plan = previous.read_bytes().decode("utf-8")
    if hashlib.sha256(old_plan.encode()).hexdigest() != request["plan_hash"]:
        raise WorkflowError("Requested plan identity is stale")
    return old_plan


REOPENED = "revision.reopened"
OPENING = "revision.opening"


def _opened(store: RunStore, run_id: str) -> dict | None:
    """The record of the researcher revision this run opened, if it did."""
    found = [
        e["data"] for e in store.events() if e["kind"] == REOPENED and e["data"]["run_id"] == run_id
    ]
    return found[-1] if found else None


def _opening(store: RunStore, run_id: str) -> dict | None:
    """The marker written before the reopen began: what was decided and at which attempt."""
    found = [
        e["data"] for e in store.events() if e["kind"] == OPENING and e["data"]["run_id"] == run_id
    ]
    return found[-1] if found else None


def _request_recorded(store: RunStore, run_id: str) -> bool:
    """True when the researcher's request was journaled after this run's opening marker."""
    started = False
    for e in store.events():
        if e["kind"] == OPENING and e["data"]["run_id"] == run_id:
            started = True
        elif (
            started
            and e["kind"] == "researcher.response"
            and e["data"].get("action") == "REQUEST_CHANGES"
        ):
            return True
    return False


def serving_researcher(run: Run) -> bool:
    """True while the attempt that opened this run's researcher revision has not queued it yet."""
    opened = _opened(run.store, run.ctx.run_id)
    return opened is not None and opened["attempt"] == run.store.state.attempt


def _locked_plan_matches(run: Run) -> bool:
    """The copied workspace is the state the prior run locked: its published plan has the locked
    bytes, and the plan under revision is the one that plan was published from (an incomplete
    plan is published with its open findings appended, so the two hashes differ then)."""
    store, revision = run.store, run.ctx.revision
    prior = revision.prior if revision else None
    if prior is None or not prior.exists("lock", "lock.json"):
        return False
    lock = prior.read_json("lock", "lock.json")
    try:
        published = (store.path / "stage-07" / "exp_plan.md").read_bytes()
        plan = hashlib.sha256(plan_text(store).encode()).hexdigest()
    except (OSError, TypeError, WorkflowError):
        return False
    return (
        hashlib.sha256(published).hexdigest() == lock["plan_sha256"]
        and plan == lock["reviewed_plan_sha256"]
    )


def open_revision(run: Run) -> None:
    """Start a researcher revision (``ctx.revision``) once per run.

    The workspace copied from the prior run is in its locked state: it must hold the plan the
    prior run locked, and it is reopened the way a change request at the plan gate reopens it.
    Without a copied lock (every step ran fresh) the findings are only journaled. Feedback with
    no finding and no note asks for nothing: the run goes on as it would without a revision.

    The reopen is written in three journaled steps (marker, request, archive) that each skip
    what an interrupted attempt already did, so a resume finishes it instead of repeating it."""
    store, revision = run.store, run.ctx.revision
    if revision is None or not (revision.findings or revision.notes):
        return
    if _opened(store, run.ctx.run_id):
        return
    opening = _opening(store, run.ctx.run_id)
    if opening is None:
        reopen = revision.reused and store.state.stage == 7
        if reopen and not _locked_plan_matches(run):
            raise StepError(
                "PLAN_PROVENANCE",
                "the plan to revise differs from the plan the prior run locked",
            )
        opening = {"run_id": run.ctx.run_id, "attempt": store.state.attempt, "reopen": reopen}
        store.event(OPENING, opening)
    if not _request_recorded(store, run.ctx.run_id):
        lines = [
            f"{f.finding_id} [{f.severity.value}] {f.anchor.locator}: {f.issue}"
            + (f" (suggestion: {f.suggestion})" if f.suggestion else "")
            for f in revision.findings
        ]
        pi = any(f.author == "pi" for f in revision.findings)
        record_reply(
            run,
            action="REQUEST_CHANGES",
            text="\n".join([*revision.notes, *lines]),
            researcher="pi" if pi else "researcher",
        )
        # The request opens its own revision: the allowance counted before it was recorded.
        run.cfg.max_refinements += 1
    if opening["reopen"]:
        if store.state.attempt == opening["attempt"]:
            store.archive_from(4)
        store.update(stage=4)
    else:
        keep_best_plan(store)
    store.event(REOPENED, {"run_id": run.ctx.run_id, "attempt": store.state.attempt})


def researcher_records(run: Run) -> list[dict]:
    """The researcher findings the reviser must answer, while this attempt serves them."""
    revision = run.ctx.revision
    if revision is None or not serving_researcher(run):
        return []
    return [
        {
            "finding_id": f.finding_id,
            "author": f.author,
            "anchor": f.anchor.locator,
            "severity": f.severity.value,
            "category": f.category.value,
            "issue": f.issue,
            "suggestion": f.suggestion or "",
        }
        for f in revision.findings
    ]


def with_finding_records(
    store: RunStore, objections: dict[str, str], extra: list[dict] | None = None
) -> dict[str, str]:
    records = []
    for stage, name in (
        (4, "methodologist_review.json"),
        (4, "skeptic_review.json"),
        (5, "final_review.json"),
    ):
        try:
            found = store.bound_findings(stage, name, store.state.attempt)
        except FileNotFoundError:
            continue
        # The reviser answers by finding_id; a raw reviewer id (F1 from both critics) misleads it.
        records.extend({k: v for k, v in f.items() if k != "id"} for f in found)
    records.extend(extra or [])
    return objections | {"revision_findings": json.dumps(records, ensure_ascii=False)}


def plan_diff(old_plan: str, revised_plan: str) -> str:
    lines = difflib.unified_diff(
        old_plan.splitlines(),
        revised_plan.splitlines(),
        fromfile="previous_plan",
        tofile="revised_plan",
        lineterm="",
    )
    return (
        "\n".join(lines) + "\n"
        if old_plan != revised_plan
        else ("No differences between the previous and revised plan.\n")
    )


def response_text(output: AgentOutput) -> str:
    """The designer's disposition of the objections: summary, then each finding."""
    parts = [output.recommended_action] if output.recommended_action else []
    if output.findings:
        parts.append(
            "\n".join(
                f"- {f.id} ({f.severity}): {f.issue}\n  Disposition: {f.suggestion}"
                for f in output.findings
            )
        )
    return "\n\n".join(parts) or (
        "No separate disposition supplied; the final checker must assess every objection."
    )


def queue_revision(
    run: Run, plan: str, objections: dict[str, str], *, counts_as_refinement: bool = True
) -> None:
    """Record a revision to do and archive the stages it replaces; the next critique does it."""
    store = run.store
    objections = with_finding_records(store, objections, researcher_records(run))
    store.event(
        "revision.pending", {"attempt": store.state.attempt, "plan": plan, "objections": objections}
    )
    if counts_as_refinement:
        store.update(refinements=store.state.refinements + 1)
    store.archive_from(4)


def requeue_revision(run: Run) -> None:
    """Redo the latest queued revision after a reply to its question (no new refinement)."""
    store = run.store
    recorded = [e["data"] for e in store.events() if e["kind"] == "revision.pending"]
    if not recorded:
        raise WorkflowError("No revision is queued")
    store.event("revision.pending", {**recorded[-1], "attempt": store.state.attempt})
    store.archive_from(4)


def reframe(run: Run, objections: dict[str, str]) -> None:
    """Persist the objections before archiving, so a stop cannot lose why we reframe."""
    store = run.store
    store.event("reframe.objections", {"attempt": store.state.attempt, "objections": objections})
    store.update(refinements=store.state.refinements + 1)
    store.archive_from(2)


def reframe_inputs(store: RunStore) -> dict[str, str]:
    recorded = [e["data"] for e in store.events() if e["kind"] == "reframe.objections"]
    if not recorded:
        return {}
    return {"reframe_objections": json.dumps(recorded[-1]["objections"], ensure_ascii=False)}


def _rejoinders(run: Run, objections: dict[str, str]) -> None:
    """Each critic answers the designer's response; an accepted rejoinder is never re-run."""
    store = run.store
    for critic in CRITICS:
        name = critic + "_rejoinder"
        if (store.path / "stage-04" / (name + ".json")).is_file():
            continue
        peer = next(c for c in CRITICS if c != critic)
        own = {k: v for k, v in objections.items() if k in {critic + "_review", "final_objections"}}
        if not own:
            raise WorkflowError(f"No objection document for the {critic} rejoinder")
        workspace = (
            inputs(store, exclude_roles=frozenset({peer, peer + "_rejoinder"}))
            | {
                "research_brief": store.read(2, "research_brief.md"),
                "plan": store.read(4, "revised_plan.md"),
                "plan_diff": store.read(4, "plan_diff.md"),
                "response": store.read(4, "response.md"),
                "revision_responses": store.read(4, "revision_responses.md"),
            }
            | own
        )
        required = [
            HYPOTHESES_INPUT,
            "plan",
            "plan_diff",
            "response",
            *own,
            *with_resources(store, workspace),
        ]
        agent(run, name, 4, name, workspace, required)


def run_revision(run: Run, old_plan: str, objections: dict[str, str]) -> bool:
    """Revise the plan, then collect the critics' rejoinders. True when the reviser asks."""
    store = run.store
    store.update(stage=4)
    # route.json is written last, so a resumed run never replays an accepted revision.
    if not (store.path / "stage-04" / "route.json").is_file():
        workspace = (
            inputs(store)
            | {"research_brief": store.read(2, "research_brief.md"), "plan": old_plan}
            | objections
        )
        output = agent(
            run,
            "revision",
            4,
            "revised_plan",
            workspace,
            with_replies(
                workspace,
                HYPOTHESES_INPUT,
                "research_brief",
                "plan",
                *objections,
                *with_resources(store, workspace),
            ),
        )
        if store.state.profile is not None:
            output.markdown = resource_notes(store, output.markdown)
            output.markdown = index_plan(run, 4, output.markdown)
            store.write(4, "revised_plan.md", output.markdown)
        for name, text in objections.items():
            store.write(4, name + ".md", text)
        store.write(4, "response.md", response_text(output))
        store.write(
            4,
            "revision_responses.md",
            json.dumps([r.model_dump() for r in output.responses], ensure_ascii=False, indent=2),
        )
        store.write(4, "plan_diff.md", plan_diff(old_plan, output.markdown))
        asking = output.needs_input and bool(output.question.strip())
        store.write(
            4, "route.json", json.dumps({"choice": "ASK_RESEARCHER" if asking else "CHECK"})
        )
    outputs = [
        "revised_plan.md",
        "revised_plan.json",
        "response.md",
        "revision_responses.md",
        "plan_diff.md",
        "route.json",
    ] + [name + ".md" for name in objections]
    if store.state.profile is not None:
        outputs.append("index.json")
    asking = json.loads(store.read(4, "route.json"))["choice"] == "ASK_RESEARCHER"
    if not asking:
        _rejoinders(run, objections)
        outputs += [
            "methodologist_rejoinder.md",
            "methodologist_rejoinder.json",
            "skeptic_rejoinder.md",
            "skeptic_rejoinder.json",
        ]
    dependencies = [(1, "hypothesis.md"), (2, "research_brief.md"), (3, "draft_plan.md")]
    store.complete(4, dependencies, outputs)
    set_plan(store, 4, "revised_plan.md")
    if not any(
        e["kind"] == "revision.completed" and e["data"]["attempt"] == store.state.attempt
        for e in store.events()
    ):
        metadata = json.loads(store.read(4, "revised_plan.json"))
        data = {
            "attempt": store.state.attempt,
            "round": max(1, store.state.attempt - 1),
            "before": old_plan,
            "after": store.read(4, "revised_plan.md"),
            "patch": store.read(4, "plan_diff.md"),
            "responses": metadata.get("responses", []),
            "findings": json.loads(objections.get("revision_findings", "[]")),
        }
        store.event("revision.completed", data)
        deliver_revision(run.ctx, store, data)
    return asking
