"""Legal routes after a review, and the one choice a judge makes (REVISE or REFRAME)."""

import json
from collections.abc import Sequence

from logos_experiment_design.contracts import AgentOutput, Finding, WorkflowError
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.runtime.jev import Question
from logos_experiment_design.steps.common import can_refine, load, major_fix
from logos_experiment_design.workspace import Run

_REFINE_QUESTION = Question(
    "The plan has open MAJOR findings that require a change. Decide whether editing the "
    "current plan fixes them, or whether the framing of the research must be redone first.",
    {
        "REVISE": (
            "Every open finding can be fixed by editing the current plan (protocol, "
            "measurements, controls, baselines, seeds, analysis, reporting) while the research "
            "brief's framing of the question and hypotheses stays valid."
        ),
        "REFRAME": (
            "At least one open finding shows the framing itself is wrong: as framed the design "
            "cannot test a stated hypothesis, compares the wrong things, or uses the wrong unit "
            "of analysis, so the research brief must be redone before any plan edit."
        ),
    },
)


def route(run: Run, options: list[str], outputs: list[AgentOutput]) -> str:
    """Pick the route by code rule; the judge only chooses between REVISE and REFRAME."""
    store = run.store
    if len(options) == 1:
        store.event("route", {"choice": options[0], "automatic": True, "rule": "sole_option"})
        return options[0]
    if "ASK_RESEARCHER" in options and any(o.needs_input and o.question.strip() for o in outputs):
        store.event("route", {"choice": "ASK_RESEARCHER", "automatic": True, "rule": "needs_input"})
        return "ASK_RESEARCHER"
    for progress in ("DESIGN", "CHECK", "PRESENT"):
        if progress in options:
            store.event("route", {"choice": progress, "automatic": True, "rule": "no_open_fix"})
            return progress
    refinements = [o for o in ("REVISE", "REFRAME") if o in options]
    if len(refinements) == 1:
        store.event(
            "route", {"choice": refinements[0], "automatic": True, "rule": "single_refinement"}
        )
        return refinements[0]
    if refinements and not any(major_fix(f) for o in outputs for f in o.findings):
        # Only a code check (seeds, index) is open: a mechanical defect is revised, not reframed.
        store.event("route", {"choice": "REVISE", "automatic": True, "rule": "code_check_fix"})
        return "REVISE"
    if refinements:
        return _judge_refinement(run, outputs)
    if "STOP" in options:
        store.event("route", {"choice": "STOP", "automatic": True, "rule": "no_progress_possible"})
        return "STOP"
    raise WorkflowError(f"No legal route for options {options}; this should be unreachable")


def _judge_refinement(run: Run, outputs: list[AgentOutput]) -> str:
    store, cfg, judge = run.store, run.cfg, run.judge
    options = list(_REFINE_QUESTION.options)
    open_findings = [
        {
            "id": f.id,
            "severity": f.severity,
            "category": f.category,
            "issue": f.issue,
            "consequence": f.consequence,
            "suggestion": f.suggestion,
        }
        for o in outputs
        for f in o.findings
        if major_fix(f)
    ]
    if store.state.jev_calls >= cfg.jev_max_calls:
        raise WorkflowError("JEV call allowance exhausted")
    remaining = cfg.jev_max_calls - store.state.jev_calls
    if hasattr(judge, "max_attempts"):
        judge.max_attempts = min(3, remaining)
    failure = None
    decisions = {}
    try:
        decisions = judge.decide(
            {"stage": store.state.stage, "open_findings": open_findings},
            {"next": _REFINE_QUESTION},
        )
    except Exception as exc:
        failure = exc
    attempts = getattr(judge, "last_attempts", None)
    if not attempts:
        decision = decisions.get("next")
        tokens = decision.tokens if decision else None
        attempts = [
            {
                "status": "error" if failure else "success",
                "tokens_in": tokens,
                "tokens_out": 0 if tokens is not None else None,
            }
        ]
    known_tokens = 0
    invalid_usage = False
    for attempt in attempts:
        store.event("provider.usage", {"provider": "jev", **attempt})
        counts = [attempt.get("tokens_in"), attempt.get("tokens_out")]
        invalid_usage |= any(
            value is not None
            and (not isinstance(value, int) or isinstance(value, bool) or value < 0)
            for value in counts
        )
        if all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in counts
        ):
            known_tokens += sum(counts)
    # The judge reports no usage to the client; its known tokens go to the engine's count.
    cfg.budget.charge(known_tokens, "review")
    store.update(jev_calls=store.state.jev_calls + len(attempts))
    if invalid_usage:
        raise WorkflowError("JEV returned invalid token usage")
    if store.state.jev_calls > cfg.jev_max_calls:
        raise WorkflowError("JEV call allowance exceeded")
    if failure:
        raise WorkflowError("JEV provider failed") from failure
    decision = decisions.get("next")
    if decision is None or decision.choice not in options:
        raise WorkflowError("JEV returned a missing or illegal choice")
    if cfg.budget.over:
        raise WorkflowError("Run token allowance exceeded")
    store.event(
        "route",
        {
            "choice": decision.choice,
            "automatic": False,
            "rule": "jev_refinement",
            "probabilities": decision.probabilities,
            "confidence": decision.confidence,
        },
    )
    return decision.choice


def critic_options(
    run: Run,
    method: AgentOutput,
    skeptic: AgentOutput,
    changes_requested: bool,
    deterministic: Sequence[Finding] = (),
) -> tuple[list[str], bool]:
    """Legal routes after the critics, and whether STOP stands alone only because of limits."""
    # A code check on the draft calls for a revision only when one is left; otherwise the
    # final check reports it as before.
    material = any(major_fix(f) for o in [method, skeptic] for f in o.findings) or (
        any(major_fix(f) for f in deterministic) and can_refine(run, "REVISE")
    )
    options = (
        []
        if material or changes_requested or method.needs_input or skeptic.needs_input
        else ["CHECK"]
    )
    paths = ["REVISE"] if changes_requested else ["REVISE", "REFRAME"]
    # A revision is offered only for an open MAJOR fix finding (or a researcher's request).
    revisable = material or changes_requested
    available = [path for path in paths if revisable and can_refine(run, path)]
    if changes_requested and available:
        # The researcher asked for changes: the judge does not overrule them (live: the judge
        # chose STOP after three change requests, so none was ever revised).
        return available, False
    options += available
    if any(o.needs_input and o.question.strip() for o in (method, skeptic)):
        options.append("ASK_RESEARCHER")
    # STOP is legal only when no other route is (live: a judge offered STOP chose it over clean
    # and fixable plans alike); `forced` says whether limits removed the refinements.
    if not options:
        options.append("STOP")
    return options, options == ["STOP"] and revisable and available != paths


def final_review_names(store: RunStore) -> list[str]:
    optional = (
        "final_objections",
        "plan_diff",
        "revision_responses",
        "methodologist_rejoinder",
        "skeptic_rejoinder",
    )
    return ["methodologist_review", "skeptic_review", "response"] + [
        name for name in optional if (store.path / "stage-04" / (name + ".md")).is_file()
    ]


def maintained(store: RunStore, review_names: list[str]) -> list[AgentOutput]:
    return [
        load(store, 4, name)
        for name in ("methodologist_rejoinder", "skeptic_rejoinder")
        if name in review_names
    ]


def final_options(run: Run, final: AgentOutput, held: list[AgentOutput]) -> tuple[list[str], bool]:
    fixable = any(major_fix(f) for o in [final, *held] for f in o.findings)
    # A review stopped by its budget did not inspect the plan: it cannot be presented as
    # reviewed complete.
    unfinished = any(f.id == "review-incomplete" for o in [final, *held] for f in o.findings)
    material = final.needs_input or fixable or unfinished
    options = [] if material else ["PRESENT"]
    paths = ["REVISE", "REFRAME"]
    # MAJOR needs_evidence findings alone do not call for a revision: the plan is presented
    # with them listed under Limitations.
    available = [path for path in paths if fixable and can_refine(run, path)]
    options += available
    if final.needs_input and final.question.strip():
        options.append("ASK_RESEARCHER")
    # STOP is legal only when no other route is; `forced` says whether limits caused that.
    if not options:
        options.append("STOP")
    return options, options == ["STOP"] and fixable and available != paths


def previous_final(store: RunStore) -> tuple[list[Finding], str] | None:
    """The model's findings and plan of the most recent archived final check, if any.

    Code re-checks its own findings every round, so they and `review-incomplete` are left out.
    A reframe discards the framing, so a final check archived at or before one does not carry.
    """
    root = store.path / "attempts"
    reframed = max(
        (e["data"]["attempt"] for e in store.events() if e["kind"] == "reframe.objections"),
        default=0,
    )
    numbers = sorted(
        (n for d in root.glob("*") if d.name.isdigit() and (n := int(d.name)) > reframed),
        reverse=True,
    )
    for number in numbers:
        archive = root / str(number)
        try:
            raw = json.loads(
                (archive / "stage-05" / "final_review.json").read_text(encoding="utf-8")
            )
            plan = (archive / "stage-04" / "revised_plan.md").read_text(encoding="utf-8")
            code = archive / "stage-05" / "deterministic_findings.json"
            own = (
                {f["id"] for f in json.loads(code.read_text(encoding="utf-8"))}
                if code.exists()
                else set()
            )
            own.add("review-incomplete")
            findings = [Finding.model_validate(f) for f in raw["findings"]]
            return [f for f in findings if f.id not in own], plan
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None
