"""Helpers the steps share: workspace documents, agents, assumptions and plan checks."""

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.contracts import AgentOutput, Finding, WorkflowError
from logos_experiment_design.data_card import stored_card
from logos_experiment_design.packs import Pack, load_pack, validators
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.publication.experiment_index import (
    ExperimentIndex,
    check_index,
    extract_index,
    rebind_index,
)
from logos_experiment_design.publication.spec_table import with_spec_table
from logos_experiment_design.vocabulary import REVIEW_ROLES
from logos_experiment_design.workflow.convergence import due_later, keep_in_fix_loop
from logos_experiment_design.workflow.plan_rules import (
    changed_rules,
    unanswered_rule_changes,
    unapproved_resources,
    uncovered_validity_lenses,
    unmatched_numbers,
)
from logos_experiment_design.workspace import Run

# The input may hold several hypotheses; the path is unchanged so old runs resume.
HYPOTHESES_INPUT = "stage-01/hypothesis.md"
CRITICS = ("methodologist", "skeptic")

# An agent question that no researcher answers is settled with its default option and recorded
# as an assumption (questions never block). The reply says so, because a model-written default is
# not researcher intent (a real auto run added a requirement that then steered the whole plan).
ASSUMED_ANSWER = (
    "No researcher answered this question. The engine assumed the default option and recorded "
    "it as an assumption; it is not researcher intent. Do not add a requirement because of it. "
    "List this question under Limitations as an open assumption for the researcher to confirm."
)


def inputs(
    store: RunStore, *, critic_round: bool = False, exclude_roles: frozenset[str] = frozenset()
) -> dict[str, str]:
    """The workspace documents every agent may read: sources, replies, accepted calculations."""
    result = dict(store.sources())
    events = store.events()
    replies = [e["data"] for e in events if e["kind"] == "researcher.response"]
    result["researcher_responses"] = json.dumps(replies, ensure_ascii=False, indent=2)
    accepted_tasks = {e["data"]["task"] for e in events if e["kind"] == "agent.accepted"}
    calculations = [
        e["data"]
        for e in events
        if e["kind"] == "calculation"
        and e["data"].get("task") in accepted_tasks
        and e["data"]["result"].get("status") == "computed"
        and not (critic_round and _peer_critic_task(store, e["data"]["task"]))
        and e["data"]["task"].split(":")[0] not in exclude_roles
    ]
    result["prior_accepted_calculations"] = json.dumps(calculations, ensure_ascii=False, indent=2)
    return result


def _peer_critic_task(store: RunStore, task: str) -> bool:
    role, attempt, stage = task.split(":")[:3]
    return role in set(CRITICS) and attempt == str(store.state.attempt) and stage == "4"


def with_replies(workspace: dict[str, str], *names: str) -> list[str]:
    """Required documents: the given names plus the replies document when it holds any."""
    return [
        *names,
        *(["researcher_responses"] if workspace["researcher_responses"] != "[]" else []),
    ]


def with_resources(store: RunStore, workspace: dict[str, str]) -> list[str]:
    """Add the resource register to the workspace; the names of the required documents it adds."""
    if not (store.path / "stage-03" / "resources.md").is_file():
        return []
    workspace["resources"] = store.read(3, "resources.md")
    return ["resources"]


def metadata(output: AgentOutput) -> str:
    return output.model_dump_json(exclude={"markdown"})


def load(store: RunStore, stage: int, name: str) -> AgentOutput:
    return AgentOutput(
        markdown=store.read(stage, name + ".md"), **json.loads(store.read(stage, name + ".json"))
    )


def _pack(store: RunStore) -> Pack | None:
    """The methodology of the run; the analysis role always has its pack."""
    state = store.state
    if state.role == "analysis":
        return load_pack(state.profile, role="analysis")
    return load_pack(state.profile) if state.profile is not None else None


def agent(
    run: Run,
    role: str,
    stage: int,
    name: str,
    workspace: dict[str, str],
    required: list[str],
) -> AgentOutput:
    run.ctx.checkpoint()
    store = run.store
    store.event("agent.started", {"role": role, "stage": stage})
    client = run.review_llm if role in REVIEW_ROLES else run.llm
    output = run_specialist(
        role,
        store,
        client,
        run.cfg,
        workspace,
        required,
        pack=_pack(store),
        ctx=run.ctx,
    )
    if role in REVIEW_ROLES:
        due_later(output)
        keep_in_fix_loop(output)
    store.write(stage, name + ".md", output.markdown)
    store.write(stage, name + ".json", metadata(output))
    return output


# -- questions: the run never waits ----------------------------------------------------------------


def asking(outputs: Sequence[AgentOutput]) -> list[AgentOutput]:
    """Outputs that ask: a blocking question goes first, an optional one only when none blocks."""
    return [o for o in outputs if o.needs_input and o.question.strip()] or [
        o for o in outputs if o.question.strip()
    ]


def record_reply(
    run: Run,
    *,
    action: str,
    text: str,
    researcher: str,
    question: str = "",
    options: Sequence[str] = (),
    option: int | None = None,
) -> dict:
    """Journal a reply (researcher or system) so agents read it and publication lists it."""
    store = run.store
    sources = json.dumps(store.sources(), ensure_ascii=False, sort_keys=True)
    brief = store.read(2, "research_brief.md") if store.valid(2) else ""
    record = {
        "action": action,
        "text": text,
        "researcher": researcher,
        "revision": store.state.attempt,
        "timestamp": datetime.now(UTC).isoformat(),
        "plan_hash": store.state.plan_hash,
        "question": question,
        "option": option,
        "option_text": options[option - 1] if option is not None else None,
        "source_brief_hash": hashlib.sha256((sources + brief).encode()).hexdigest(),
    }
    store.event("researcher.response", record)
    return record


def assume(run: Run, outputs: Sequence[AgentOutput]) -> None:
    """Settle the agents' question with its default option and carry on.

    The assumption goes to the engine (artifact metadata) and to
    the workspace journal (publication headers, the replies the agents read).
    """
    found = asking(outputs)
    if not found:
        raise WorkflowError("An agent question requires a concrete question")
    first = found[0]
    options = list(first.options)
    option = first.default if 1 <= first.default <= len(options) else None
    chosen = options[option - 1] if option else ""
    store = run.store
    run.ctx.assume(
        first.question,
        options,
        chosen,
        "no researcher answered; the engine chose the default option",
    )
    store.event(
        "assumption.recorded",
        {
            "question": first.question,
            "options": options,
            "default": option,
            "chosen": chosen,
            "step": run.ctx.step_key,
            "attempt": store.state.attempt,
        },
    )
    record_reply(
        run,
        action="ANSWER",
        text=ASSUMED_ANSWER,
        researcher="system",
        question=first.question,
        options=options,
        option=option,
    )


# -- the current plan ----------------------------------------------------------------------


def plan_text(store: RunStore) -> str:
    return store.read(store.state.plan_stage, store.state.plan_name)


def major_fix(finding: Finding) -> bool:
    return finding.severity == "MAJOR" and finding.kind == "fix"


def index_plan(run: Run, stage: int, document: str) -> str:
    """Write the stage's index and return the final plan, which the caller stores: in the
    analysis role code adds the analysis specification table, so the index hash names the
    stored bytes."""
    store = run.store
    analysis = store.state.role == "analysis"
    index = extract_index(
        store,
        run.llm,
        run.cfg,
        document,
        store.read(1, "hypothesis.md"),
        analysis=analysis,
        ctx=run.ctx,
    )
    if analysis:
        document = with_spec_table(document, index)
    index = rebind_index(index, document)
    if (
        store.state.role == "benchmark"
        and store.state.profile
        and store.state.profile.research_type
    ):
        for experiment in index.experiments:
            if experiment.type == "base":
                experiment.type = store.state.profile.research_type
    store.write(stage, "index.json", index.model_dump_json(by_alias=True, indent=2))
    return document


def resource_notes(store: RunStore, document: str) -> str:
    try:
        resources = json.loads(store.read(3, "resources.json"))
    except FileNotFoundError:
        return document
    missing = [s for s in resources.get("shortfalls", []) if s not in document]
    return document + (
        "\n\n## Limitations\n" + "\n".join(f"- {s}" for s in missing) + "\n" if missing else ""
    )


def merge_deterministic(model: list[Finding], deterministic: Sequence[Finding]) -> list[Finding]:
    """Keep the code's verdict: drop a model finding that repeats a deterministic one."""

    def norm(text: str) -> str:
        return " ".join(text.split()).casefold()

    ids = {f.id for f in deterministic}
    issues = {norm(f.issue) for f in deterministic}
    kept = [f for f in model if f.id not in ids and norm(f.issue) not in issues]
    return [*kept, *deterministic]


def _code_finding(
    identifier: str, category: str, anchor: str, issue: str, suggestion: str
) -> Finding:
    return Finding(
        id=identifier,
        severity="MAJOR",
        category=category,
        anchor=anchor,
        issue=issue,
        consequence="The plan breaks a rule that keeps its numbers, rules or resources honest.",
        suggestion=suggestion,
    )


def _frozen_rule_changes(store: RunStore, plan: str) -> list[str]:
    """Decision-rule sections the latest revision changed without an objection that asks for it."""
    pending = [e["data"] for e in store.events() if e["kind"] == "revision.pending"]
    if not pending or pending[-1]["attempt"] + 1 != store.state.attempt:
        return []
    changed = changed_rules(pending[-1]["plan"], plan)
    if not changed:
        return []
    try:
        responses = json.loads(store.read(4, "revision_responses.md"))
        records = json.loads(store.read(4, "revision_findings.md"))
    except (FileNotFoundError, ValueError):
        responses, records = [], []
    return unanswered_rule_changes(changed, records, responses)


def _plan_rule_findings(
    store: RunStore, plan: str, index: ExperimentIndex, resources: dict, *, revised: bool
) -> list[Finding]:
    findings = []
    accepted = {e["data"]["task"] for e in store.events() if e["kind"] == "agent.accepted"}
    calculations = [
        e["data"]
        for e in store.events()
        if e["kind"] == "calculation"
        and e["data"].get("task") in accepted
        and e["data"]["result"].get("status") == "computed"
    ]
    numbers = unmatched_numbers(plan, store.sources().values(), calculations, store.quantities())
    for key, severity, anchor in (
        ("rule", "MAJOR", "Decision rules"),
        ("other", "MINOR", "Power and sample size"),
    ):
        if numbers[key]:
            finding = _code_finding(
                f"numbers-{key}",
                "statistics",
                anchor,
                "These numbers have no provenance (not calculated, not in a source, not declared "
                "as an assumption): " + ", ".join(numbers[key][:10]) + ".",
                "Compute each with the calculate tool, quote it from a supplied source, or declare "
                "it under Assumptions with a one-line justification.",
            )
            finding.severity = severity
            findings.append(finding)
    if revised and (rules := _frozen_rule_changes(store, plan)):
        # MINOR: the check compares Markdown sections, so a renamed or regrouped section looks
        # like a changed rule (seen in a real run). It is shown, not revised in a loop.
        finding = _code_finding(
            "rules-1",
            "control",
            "Decision rules",
            "The revision changed or moved decision-rule sections that no objection asked to "
            "change: " + ", ".join(rules[:5]) + ".",
            "Restore the frozen rule, or answer an objection that names it.",
        )
        finding.severity = "MINOR"
        findings.append(finding)
    if lenses := uncovered_validity_lenses(plan, analysis=store.state.role == "analysis"):
        # MINOR: coverage is disclosure, not correctness; the finding makes the gap visible.
        finding = _code_finding(
            "validity-1",
            "other",
            "Threats to validity",
            "The plan's Threats to validity section is missing or does not cover: "
            + ", ".join(lenses)
            + ".",
            "Add a ## Threats to validity section with one short paragraph per lens: how the "
            "plan controls the threat and what risk remains.",
        )
        finding.severity = "MINOR"
        findings.append(finding)
    if resources.get("resources") and (named := unapproved_resources(index, resources)):
        findings.append(
            _code_finding(
                "resources-1",
                "baseline",
                "Experiment index",
                "The plan names datasets or baselines that are not approved resources: "
                + ", ".join(named[:10])
                + ".",
                "Use only the approved resources by id or name; a new resource needs the "
                "researcher's approval at the resources gate.",
            )
        )
    return findings


def deterministic_findings(
    store: RunStore, stage: int | None = None, plan_name: str | None = None
) -> list[Finding]:
    stage = stage or store.state.plan_stage
    plan = store.read(stage, plan_name or store.state.plan_name)
    # Heading and hash mismatches are mechanical: code repairs them before any check.
    index = rebind_index(ExperimentIndex.model_validate_json(store.read(stage, "index.json")), plan)
    try:
        resources = json.loads(store.read(3, "resources.json"))
    except FileNotFoundError:
        resources = {}
    ids = re.findall(r"^## (H\d+)\b", store.read(1, "hypothesis.md"), re.M)
    if store.state.role == "analysis":
        resources = resources | {
            "data_card": stored_card(store.path),
            "plan": plan,
            "hypothesis_ids": ids,
            "hypotheses": store.hypotheses(),
        }
    pack = load_pack(store.state.profile, role=store.state.role)
    findings = check_index(index, plan, ids) + validators.run(pack, index, resources)
    findings += _plan_rule_findings(
        store, plan, index, resources, revised=stage == 4 and plan_name in {None, "revised_plan.md"}
    )
    for i, shortfall in enumerate(resources.get("shortfalls", [])):
        findings.append(
            Finding(
                id=f"shortfall-{i}",
                severity="MINOR",
                category="baseline",
                anchor="Limitations",
                issue=shortfall,
                consequence="Resource minimum is not established",
                suggestion="Disclose the shortfall",
                kind="needs_evidence",
            )
        )
    store.activity(
        "experiment_design.index.checked",
        actor="validator",
        summary=f"Index checked: {len(findings)} findings",
        payload={"count": len(findings)},
    )
    return findings


# Specialist runs a path still needs, so the fresh final check always keeps its allowance.
_REFINE_TASKS = {
    "REVISE": 4,  # revision, two rejoinders, final check
    "REFRAME": 5,  # framing, design, two critics, final check
    "REQUEST_CHANGES": 6,  # two critics, revision, two rejoinders, final check
}
# Profiled runs also call the indexer, and a reframe reruns the surveyor and selector.
_PROFILED_EXTRA_TASKS = {"REVISE": 1, "REFRAME": 3, "REQUEST_CHANGES": 1}


def refine_reserve(path: str, task_max_tokens: int, *, profiled: bool = False) -> int:
    return (_REFINE_TASKS[path] + profiled * _PROFILED_EXTRA_TASKS[path]) * task_max_tokens


def can_refine(run: Run, path: str) -> bool:
    state = run.store.state
    return (
        state.refinements < run.cfg.max_refinements
        and run.cfg.budget.remaining
        >= refine_reserve(path, run.cfg.task_max_tokens, profiled=state.profile is not None)
    )
