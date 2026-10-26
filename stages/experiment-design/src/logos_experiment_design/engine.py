"""The experiment-design engine: seven steps, their loops and gates, and the artifacts they make.

    understand -> ground -> design -> critique -> verify -> lock -> suggest

``suggest`` runs after the plan is locked and only for a run with a data card: it suggests public
datasets beside the plan and never changes it.

Read this file to know what the engine does; the science of each step is in ``steps/``.
"""

from functools import partial
from importlib import metadata
from pathlib import Path

from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    EXPERIMENT_DESIGN_RESOURCES,
    HYPOTHESIS_HYPOTHESES,
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    GateAnswer,
    GateKind,
    InteractionMode,
    Phase,
    ResearchProfile,
)
from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_DATA_SUGGESTIONS,
    HYPOTHESIS_EVIDENCE,
)
from logos_engine import (
    REVIEW_FINDINGS_FILE,
    REVISION_DIFF_FILE,
    REVISION_RESPONSE_FILE,
    EngineSpec,
    GateSpec,
    RunContext,
    Step,
)

from logos_experiment_design.config import ExperimentDesignSettings
from logos_experiment_design.data_card import is_analysis
from logos_experiment_design.publication.findings import (
    PLAN_DRAFT,
)
from logos_experiment_design.publication.plan import open_findings_summary
from logos_experiment_design.steps import (
    critique,
    design,
    ground,
    lock,
    suggest,
    understand,
    verify,
)
from logos_experiment_design.steps.common import record_reply, refine_reserve
from logos_experiment_design.vocabulary import (
    ACTIVITY_TYPES,
    INTEGRATIONS,
    OPTIONAL_INTEGRATIONS,
    PROFILES,
)
from logos_experiment_design.workspace import Workspaces, reuse_workspace

ENGINE_KEY = "experiment_design"
PLAN = "exp_plan.md"
RESOURCES = "resources.json"
INDEX = "experiment_index.json"
DATA_SUGGESTIONS_MARKDOWN = "experiment_design.data_suggestions_markdown/v1"
REVIEW_MODES = frozenset({InteractionMode.light})


def _version() -> str:
    try:
        return metadata.version("logos-experiment-design")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _comment_text(answer: GateAnswer) -> str:
    lines = [
        f"- [{f.anchor.locator}] {f.issue}" + (f" - {f.suggestion}" if f.suggestion else "")
        for f in answer.findings
    ]
    return "\n".join(
        [*([answer.text.strip()] if answer.text and answer.text.strip() else []), *lines]
    )


def _who(answer: GateAnswer) -> str:
    named = answer.decided_by and answer.decided_by.strip()
    return named if answer.actor == "user" and named else "system"


def build_spec(
    workspace_root: Path,
    *,
    max_refinements: int = 2,
) -> EngineSpec:
    """``workspace_root`` is the engine ``runs_root``: each run keeps its science workspace
    in ``<runs_root>/<engine_run_id>/workspace``. ``max_refinements`` bounds each revision and
    reframe edge; the request limit ``max_auto_revisions`` is the finer limit inside the steps."""
    spaces = Workspaces(workspace_root)

    def resources_payload(ctx: RunContext):
        names = [RESOURCES] if ctx.exists("ground", RESOURCES) else []
        prompt = "Review the proposed datasets, benchmarks and baselines before the design starts."
        return prompt, names

    def resources_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
        text = _comment_text(answer) if answer.action == "comment" else ""
        if not text.strip():
            return None
        run = spaces.open(ctx, listen=False)
        with run.store.execution():
            run.store.event("resources.comment", {"text": text})
        return "ground"

    def plan_payload(ctx: RunContext):
        run = spaces.open(ctx, listen=False)
        store = run.store
        if store.state.review_complete and store.valid(5) and not run.stopped:
            return "Review the experiment plan", [PLAN_DRAFT]
        prompt = (
            "The independent review did not pass. Approve the plan with its open findings "
            "or request changes.\nOpen findings:\n" + open_findings_summary(store)
        )
        return prompt, [PLAN_DRAFT]

    def plan_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
        run = spaces.open(ctx, listen=False)
        who = _who(answer)
        with run.store.execution():
            store = run.store
            if answer.action != "comment":
                record_reply(
                    run, action="APPROVE", text="Approved on the platform.", researcher=who
                )
                store.update(approval="approved")
                return None
            text = _comment_text(answer)
            if not text.strip():
                return None
            if not ctx.passes_left("critique"):
                # The runner declines the back edge: keep the plan the researcher reviewed.
                store.event(
                    "workflow.stop",
                    {
                        "reason": "the researcher asked for changes but the revision allowance "
                        "is used up: " + text
                    },
                )
                return None
            reserve = refine_reserve("REQUEST_CHANGES", run.cfg.task_max_tokens)
            if run.cfg.budget.remaining < reserve:
                reason = (
                    "the researcher asked for changes but the token allowance does not cover "
                    "a revision"
                )
                store.event("workflow.stop", {"reason": reason})
                return None
            record_reply(run, action="REQUEST_CHANGES", text=text, researcher=who)
            store.archive_from(4)
            store.update(stage=4)
            return "critique"

    loops = max_refinements
    return EngineSpec(
        engine_key=ENGINE_KEY,
        settings_model=ExperimentDesignSettings,
        version=_version(),
        steps=[
            Step("understand", "Understand", Phase.drafting, partial(understand.run, spaces)),
            Step("ground", "Ground", Phase.drafting, partial(ground.run, spaces)),
            Step("design", "Design", Phase.drafting, partial(design.run, spaces)),
            Step("critique", "Critique & Refine", Phase.reviewing, partial(critique.run, spaces)),
            Step("verify", "Verify", Phase.reviewing, partial(verify.run, spaces)),
            Step("lock", "Lock", Phase.reviewing, partial(lock.run, spaces)),
            Step("suggest", "Suggest data", Phase.reviewing, partial(suggest.run, spaces)),
        ],
        edges={
            "ground": ["ground"],
            "critique": ["critique", "understand"],
            "verify": ["critique", "understand"],
        },
        max_loops={
            ("ground", "ground"): 2,
            ("critique", "critique"): loops,
            ("critique", "understand"): loops,
            # One more than the automatic bound: a researcher change request at the last gate.
            ("verify", "critique"): loops + 1,
            ("verify", "understand"): loops,
        },
        gates=[
            GateSpec(
                key="resources_review",
                kind=GateKind.artifact_review,
                after_step="ground",
                modes=REVIEW_MODES,
                payload=resources_payload,
                apply=resources_apply,
                # One dataset the researcher uploaded (data role "analysis") needs no review.
                when=lambda ctx: ctx.exists("ground", RESOURCES) and not is_analysis(ctx),
            ),
            GateSpec(
                key="plan_review",
                kind=GateKind.artifact_review,
                after_step="verify",
                modes=REVIEW_MODES,
                payload=plan_payload,
                apply=plan_apply,
            ),
        ],
        primary_artifact=PLAN,
        output_schemas={
            PLAN: EXPERIMENT_DESIGN_EXP_PLAN,
            PLAN_DRAFT: EXPERIMENT_DESIGN_EXP_PLAN,
            RESOURCES: EXPERIMENT_DESIGN_RESOURCES,
            INDEX: EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
            suggest.DATA_SUGGESTIONS: EXPERIMENT_DESIGN_DATA_SUGGESTIONS,
            suggest.DATA_SUGGESTIONS_MD: DATA_SUGGESTIONS_MARKDOWN,
            REVIEW_FINDINGS_FILE: REVIEW_FINDINGS,
            REVISION_DIFF_FILE: REVISION_DIFF,
            REVISION_RESPONSE_FILE: REVISION_RESPONSE,
        },
        input_schemas=[
            HYPOTHESIS_HYPOTHESES,
            HYPOTHESIS_EVIDENCE,
            REVIEW_FINDINGS,
            DATASET_DATA_CARD,
            DATASET_BRIEF,
        ],
        profiles=[ResearchProfile(**p) for p in PROFILES],
        integrations=list(INTEGRATIONS),
        optional_integrations=list(OPTIONAL_INTEGRATIONS),
        activity_types=[
            *ACTIVITY_TYPES,
            f"{ENGINE_KEY}.assumption",
            f"{ENGINE_KEY}.step_retry",
            f"{ENGINE_KEY}.decision",
            f"{ENGINE_KEY}.decision.usage_assumed",
            f"{ENGINE_KEY}.agent.turn",
            f"{ENGINE_KEY}.agent.tool",
            f"{ENGINE_KEY}.agent.done",
            f"{ENGINE_KEY}.agent.usage_assumed",
            f"{ENGINE_KEY}.ask_user",
            f"{ENGINE_KEY}.ask_user_answered",
        ],
        auto_revision=True,
        reuses_prior_run=True,
        reuse_prior=reuse_workspace,
        revise_entry="critique",
    )
