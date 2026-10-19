"""Publish the current reviewed document without changing its scientific body."""

import hashlib
import json
from pathlib import Path

from logos_experiment_design.contracts import RunState, WorkflowError
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.publication.experiment_index import ExperimentIndex


def current_plan(store: RunStore) -> str:
    state = store.state
    if state.plan_stage is None or not state.plan_name or not state.plan_hash:
        raise WorkflowError("No plan is available yet; inspect the current question with status.")
    document = store.read(state.plan_stage, state.plan_name)
    if hashlib.sha256(document.encode("utf-8")).hexdigest() != state.plan_hash:
        raise WorkflowError("Current plan identity is stale; resume requires renewed review.")
    return document


def _complete(store: RunStore) -> bool:
    return bool(
        store.state.review_complete
        and store.state.plan_stage is not None
        and store.valid(store.state.plan_stage)
        and store.valid(5)
        and store.valid(6)
    )


def clarifications(store: RunStore) -> list[dict]:
    """Explanations recorded for the current plan, oldest first."""
    return [
        event["data"]
        for event in store.events()
        if event["kind"] == "clarification.answer"
        and event["data"].get("plan_hash") == store.state.plan_hash
    ]


def assumptions(store: RunStore) -> list[dict]:
    """Questions the run answered with their default option because no researcher answered."""
    return [e["data"] for e in store.events() if e["kind"] == "assumption.recorded"]


def stop_reason(store: RunStore) -> str:
    """Why the run ended before a passed review, from the latest recorded stop."""
    for event in reversed(store.events()):
        if event["kind"] == "workflow.stop":
            return str(event["data"].get("reason", ""))
    return ""


def assumptions_header(items: list[dict]) -> str:
    if not items:
        return ""
    lines = [
        f"- [{item['step']}, attempt {item['attempt']}] {item['question']} "
        f"Assumed: {item['chosen'] or 'no option listed'}"
        for item in items
    ]
    return "Assumptions made without a researcher answer:\n" + "\n".join(lines)


def question_text(state: RunState) -> str:
    """The pending question with its numbered options, for researcher views."""
    options = "".join(f"\n  {n}. {text}" for n, text in enumerate(state.question_options, 1))
    return state.question + options


def _disclosure(store: RunStore, complete: bool) -> dict:
    """Status, approval and gaps shown beside the exact Markdown, never inside it."""
    return {
        "scientific_status": "reviewed_complete" if complete else "incomplete",
        "approval": store.state.approval if complete else "pending",
        "question": store.state.question,
        "assumptions": assumptions(store),
        "review_notes": store.read(5, "final_review.md") if not complete and store.valid(5) else "",
        "gaps": []
        if complete
        else [
            "Fresh complete review is absent or invalid; inspect the current stage reviews.",
            *([f"The run ended early: {stop_reason(store)}"] if stop_reason(store) else []),
            *([store.state.question] if store.state.question else []),
        ],
    }


def render_review(store: RunStore) -> str:
    document = current_plan(store)
    complete = _complete(store)
    disclosure = _disclosure(store, complete)
    quality = "reviewed complete" if complete else "incomplete draft"
    header = f"Scientific review: {quality}. Researcher acceptance: {disclosure['approval']}."
    if disclosure["gaps"]:
        header += "\nKnown gaps:" + "".join(f"\n- {gap}" for gap in disclosure["gaps"])
    if disclosure["assumptions"]:
        header += "\n" + assumptions_header(disclosure["assumptions"])
    if disclosure["review_notes"]:
        header += "\nReview notes:\n" + disclosure["review_notes"]
    if store.state.question:
        header += f"\nResearcher question: {question_text(store.state)}"
    for item in clarifications(store):
        header += f"\nResearcher asked: {item['question']}\nExplanation: {item['markdown']}"
    return header + "\n\n" + document


def _open_findings(store: RunStore) -> list[dict]:
    """Findings of the final review, with the IDs the Platform saw; without a final review,
    the critics' findings (a stop after the critics leaves them open)."""
    if store.valid(5) and (store.path / "stage-05" / "final_review.json").is_file():
        records = store.bound_findings(5, "final_review.json", store.state.attempt)
    elif store.valid(4) and not store.tampered(5):
        records = []
        for name in ("methodologist_review.json", "skeptic_review.json"):
            if (store.path / "stage-04" / name).is_file():
                records += store.bound_findings(4, name, store.state.attempt)
    else:
        return []
    return [
        {
            "finding_id": record["finding_id"],
            "severity": record.get("severity", ""),
            "issue": record.get("issue", ""),
            "consequence": record.get("consequence", ""),
            "suggestion": record.get("suggestion", ""),
        }
        for record in records
    ]


def open_findings_summary(store: RunStore) -> str:
    """The open findings and the stop reason as plain lines, for a gate prompt."""
    lines = [f"- {f['finding_id']} ({f['severity']}): {f['issue']}" for f in _open_findings(store)]
    if reason := stop_reason(store):
        lines.append(f"- The run ended early: {reason}")
    return "\n".join(lines) or "- No specific finding was recorded."


def _open_findings_section(findings: list[dict]) -> str:
    lines = [
        "",
        "",
        "## Open findings",
        "",
        "The independent review was not satisfied when this plan was accepted.",
    ]
    if not findings:
        lines.append("No specific finding was recorded.")
    for finding in findings:
        lines.append(
            f"- {finding['finding_id']} ({finding['severity']}): {finding['issue']}"
            + (f" Consequence: {finding['consequence']}" if finding["consequence"] else "")
            + (f" Suggestion: {finding['suggestion']}" if finding["suggestion"] else "")
        )
    return "\n".join(lines) + "\n"


def _metadata(store: RunStore, *, allow_draft: bool) -> dict:
    current_plan(store)
    complete = _complete(store)
    if not complete and not allow_draft:
        raise WorkflowError("Plan is incomplete; use --allow-draft to export with disclosed gaps.")
    return {
        "run_id": store.state.run_id,
        "attempt": store.state.attempt,
        "plan_hash": store.state.plan_hash,
        **_disclosure(store, complete),
    }


def publish(store: RunStore, *, allow_draft: bool = False, allow_incomplete: bool = False) -> Path:
    """Publish the plan; ``allow_incomplete`` is the researcher accepting an unpassed review."""
    metadata = _metadata(store, allow_draft=allow_draft or allow_incomplete)
    document = current_plan(store)
    published = document
    if allow_incomplete:
        findings = _open_findings(store)
        metadata |= {
            "approval": store.state.approval,
            "review_passed": False,
            "open_findings": findings,
        }
        published = document.rstrip("\n") + _open_findings_section(findings)
    outputs = ["exp_plan.md", "publication.json"]
    if store.state.profile is not None:
        index_text = store.read(store.state.plan_stage, "index.json")
        index = ExperimentIndex.model_validate_json(index_text)
        if index.plan_sha256 != hashlib.sha256(document.encode()).hexdigest():
            raise WorkflowError("Experiment index does not match the exact reviewed plan")
        if allow_incomplete:
            index = index.model_copy(
                update={"plan_sha256": hashlib.sha256(published.encode()).hexdigest()}
            )
            index_text = index.model_dump_json(by_alias=True, indent=2) + "\n"
        store.write(7, "experiment_index.json", index_text)
        outputs.append("experiment_index.json")
    target = store.write(7, "exp_plan.md", published)
    store.write(7, "publication.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    inputs = [(store.state.plan_stage, store.state.plan_name)]
    if metadata["scientific_status"] == "reviewed_complete":
        inputs.extend([(5, "final_review.md"), (6, "researcher_review.md")])
    if store.state.profile is not None:
        inputs.append((store.state.plan_stage, "index.json"))
    store.complete(7, inputs=inputs, outputs=outputs)
    return target


def export(store: RunStore, destination: Path, *, allow_draft: bool = False) -> Path:
    with store.execution():
        return _export(store, destination, allow_draft=allow_draft)


def _export(store: RunStore, destination: Path, *, allow_draft: bool) -> Path:
    metadata = _metadata(store, allow_draft=allow_draft)
    document = current_plan(store)
    destination = Path(destination).resolve()
    run_path = store.path.resolve()
    if (
        destination == run_path
        or destination.is_relative_to(run_path)
        or run_path.is_relative_to(destination)
    ):
        raise WorkflowError("Export destination must not overlap the run directory.")
    if destination.exists():
        raise WorkflowError("Export destination already exists; choose a new directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    # Exclusive creation never replaces an existing export, including concurrent writers.
    with (destination / "exp_plan.md").open("xb") as handle:
        handle.write(document.encode("utf-8"))
    with (destination / "publication.json").open("xb") as handle:
        handle.write((json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return destination / "exp_plan.md"
