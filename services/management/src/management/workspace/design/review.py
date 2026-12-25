"""The agents of one step (ed-flow.html): the methodologist proposes, the skeptic challenges, code
checks, the researcher decides.

1. The methodologist (the stage model) reads the step's part of the plan, the question and the
   data facts (names, roles, flags: never a row) and proposes a value for a decision of the step
   (``step_propose``) or notes a risk (``step_note``). It never proposes the smallest difference
   that matters nor the researcher's declaration of what they knew: those are the researcher's.
2. The skeptic (the review model, another model) reads the same part and the proposals, not the
   methodologist's reasoning, and challenges them or the step's output (``step_challenge``).
3. Code fills the plan again with each proposal applied and says which blocking problems it
   would add or remove.

Each proposal is a ``design.suggested`` event the researcher uses or not; the whole
review is one ``design.step_review`` record. Both runs are traced in the design Workspace's
record, so the side panel shows who is working and on what. Without a model nothing runs; with
the skeptic on the methodologist's model the review says it is not independent."""

from __future__ import annotations

import json
import re
from typing import Any
from uuid import UUID

from logos_agent import CellDisclosure, Refused, Result, Role, Runtime, tool
from logos_design import Decisions, DesignError
from logos_design.model import Protocol
from logos_design.standard import standard_of
from pydantic import ValidationError

from management.core.errors import APIError
from management.workspace.configuration import model_of
from management.workspace.design import guidance, service
from management.workspace.model_errors import ended, run_or_busy
from management.workspace.models import Workspace
from management.workspace.record import CAUSATION, caused_by
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
)

KIND = "design.step_review"
#: The decisions each step's methodologist may propose a value for.
STEP_FIELDS: dict[str, tuple[str, ...]] = {
    "estimand": ("level", "population", "intercurrent", "outcome", "primary_metric", "groups"),
    "variables": ("variables", "features"),
    "rows": ("missing_mechanism",),
    "analysis": ("arms", "feature_sets"),
    "rule": ("sesoi_basis",),
    "power": (),
    "robustness": ("subgroups",),
}
#: The whole plan at once (the Improve stage of the screen): every decision an agent may propose.
STEP_FIELDS["plan"] = tuple(
    dict.fromkeys(f for fields in list(STEP_FIELDS.values()) for f in fields)
)
#: The part of the plan each step reads.
STEP_PARTS: dict[str, tuple[str, ...]] = {
    "estimand": ("estimand", "ceiling", "level"),
    "variables": ("variables", "roles", "adjust_for", "features", "balance"),
    "rows": ("strategy", "validation", "ceiling", "missing"),
    "analysis": ("matrix", "analysis", "if_then", "validation"),
    "rule": ("analysis", "precision", "readings"),
    "power": ("diagnosis", "precision", "analysis", "sample_size"),
    "robustness": ("forks", "rivals", "analysis", "e_value", "subgroups"),
}
STEP_PARTS["plan"] = tuple(dict.fromkeys(p for parts in list(STEP_PARTS.values()) for p in parts))
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")


def numbers(text: str) -> set[str]:
    """The numbers a text states, each in one form."""
    return {n.replace(",", ".").rstrip("0").rstrip(".") or "0" for n in _NUMBER.findall(text)}


def step_text(protocol: Protocol, step: str) -> str:
    """What both agents read: the question, the data facts, the decisions and the step's part."""
    body = protocol.model_dump(mode="json")
    data = body["data"]
    decisions = body["decisions"]
    if step != "plan":
        decisions = {field: decisions[field] for field in STEP_FIELDS[step] if field in decisions}
    read = {
        "step": step,
        "question": body["question"],
        "question_type": body["question_type"],
        "data": {
            "rows": data["rows"],
            "outcome": data["outcome"],
            "outcome_kind": data["outcome_kind"],
            "columns": data["columns"],
            "constraints": data.get("constraints", []),
            "sealed": data.get("sealed"),
            "looks": data.get("looks", []),
            "limitations": data.get("limitations", []),
        },
        "decisions": decisions,
        "part": {k: body.get(k) for k in STEP_PARTS[step]},
        "limits": body.get("limits", []),
    }
    return json.dumps(read, ensure_ascii=False, indent=1)


def _instructions(step: str, teach: dict[str, Any], fields: tuple[str, ...]) -> str:
    propose = (
        "For each decision of this step that should change, call step_propose once: field (one "
        f"of {', '.join(fields)}), value_json (the value as JSON, in the shape the decisions "
        "already use), reason (two sentences at most) and source (the method or "
        "paper that grounds it, or 'the data facts'). "
        if fields
        else "This step has no decision you may propose. "
    )
    return (
        "You are the methodologist of an experiment design for quantitative research on tabular "
        f"data. You work on step {step}, '{teach.get('title', step)}', which follows "
        f"{teach.get('method', 'the standard')}. What the step must hand on: "
        f"{teach.get('output', '')}. You read the step's part of the plan below: the question, "
        "the data facts (names, roles and flags, never a row) and the researcher's decisions. "
        + propose
        + "For a risk, a missing piece or a check the researcher should make, call step_note "
        "once with the text. Never propose the smallest difference that matters (sesoi) nor what "
        "the researcher knew before: those are the researcher's. Write no number the plan does "
        "not hold. When done, answer with one short sentence."
    )


SKEPTIC = (
    "You are the skeptic of an experiment design, on another model than the methodologist. You "
    "read the step's part of the plan and the methodologist's proposals, not its reasoning. "
    "Challenge what would make the result wrong, leaky or overstated: call step_challenge once "
    "per point, with target (the proposal's field, or 'step' for the step's output), text (what "
    "is wrong and why, two sentences at most) and severity ('major' when it changes the "
    "conclusion, else 'minor'). Write no number the plan does not hold. Do not restate what "
    "holds. When done, answer with one short sentence."
)


def _name(model: Any) -> str:
    name = getattr(model, "model", None)
    return name if isinstance(name, str) else type(model).__name__


async def _model(app_state, workspace_id: UUID, role: Role) -> tuple[Any, Any]:
    """The model of ``role`` and its settings, or none when it cannot be used."""
    try:
        found = await model_of(app_state, workspace_id, role)
    except APIError:
        found = None
    return (None, None) if found is None else (found.model, found.settings)


def _checked(design, field: str, value: Any) -> dict[str, Any]:
    """What code finds when the proposal is applied: whether it is a valid decision, and the
    blocking problems it adds or removes."""
    assert design.decisions is not None
    before = service.filled(design)
    was = {(p.code, p.field) for p in before.problems if p.blocking} if before else set()
    try:
        changed = Decisions.model_validate(
            {**design.decisions.model_dump(mode="json"), field: value}
        )
    except ValidationError as error:
        return {"valid": False, "message": str(error.errors()[0]["msg"])}
    original = design.decisions
    design.decisions = changed
    try:
        after = service.filled(design)
    except DesignError as error:
        return {"valid": False, "message": error.message}
    finally:
        design.decisions = original
    now = {(p.code, p.field) for p in after.problems if p.blocking} if after else set()
    return {
        "valid": True,
        "adds": sorted(f"{c} ({f})" for c, f in now - was),
        "removes": sorted(f"{c} ({f})" for c, f in was - now),
    }


def _finished(outcome, who: str) -> None:
    """An agent's turn cut short (the model provider did not answer) is not a review that found
    nothing: it is refused, so the screen offers to ask again."""
    if outcome is None or ended(outcome)[0] != "done":
        raise APIError(
            503,
            "AGENTS_UNAVAILABLE",
            f"The {who}'s model did not answer to the end: ask the agents again.",
        )


def check_step(step: str) -> None:
    """Refuse a step the agents do not review."""
    if step not in STEP_FIELDS:
        raise APIError(
            409, "NO_STEP_REVIEW", "The agents review the steps from the estimand to robustness"
        )


async def review_step(
    app_state, workspace: Workspace, design, protocol: Protocol, step: str, user_id: UUID
) -> dict[str, Any]:
    """Run the step's methodologist then its skeptic; returns the review to record."""
    check_step(step)
    s = standard_of(protocol)
    teach = (
        s.step(step)
        if step != "plan"
        else {
            "title": "The whole plan",
            "method": "the methods of the nine steps of the standard",
            "output": "a plan a committee could defend: estimand, columns, rows, analysis, rule, "
            "power and robustness that agree with each other",
        }
    )
    fields = STEP_FIELDS[step]
    stage, stage_settings = await _model(app_state, workspace.id, Role.ASSISTANT)
    review, review_settings = await _model(app_state, workspace.id, Role.CRITIC)
    if stage is None:
        raise APIError(
            409,
            "NO_MODEL",
            "No model is set for the design's agents: ask the platform admin to set the stage "
            "profile",
        )
    # the design's id opens the text, so the screen finds this design's agents among the turns
    text = f"[design {design.object_id}]\n" + step_text(protocol, step)
    known = numbers(step_text(protocol, step))
    proposals: list[dict[str, Any]] = []
    #: the call that made each proposal (its ``tool.started`` record), in the same order
    causes: list[UUID | None] = []
    notes: list[str] = []
    challenges: list[dict[str, Any]] = []

    def context(role: Role, model: Any) -> WorkspaceContext:
        return WorkspaceContext(
            app_state=app_state,
            workspace_id=workspace.id,
            study_id=workspace.project_id,
            kind="design",
            user_id=user_id,
            role=str(role),
            model=_name(model),
            design_id=design.object_id,
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed"],
        title="Suggest one part of the plan",
    )
    async def step_propose(field: str, value_json: str, reason: str, source: str) -> Result:
        """Propose a value for one decision of this step: field, the value as JSON, why, and the
        method or paper that grounds it. The researcher uses it or not. The answer says which
        blocking problems of the plan the value adds or removes."""
        if field not in fields:
            raise Refused("propose one of: " + (", ".join(fields) or "nothing in this step"))
        try:
            value = json.loads(value_json)
        except json.JSONDecodeError as error:
            raise Refused("value_json is not JSON") from error
        check = _checked(design, field, value)
        if not check["valid"]:
            raise Refused(f"not a valid {field}: {check['message']}")
        unsourced = sorted(numbers(reason) - known)
        causes.append(CAUSATION.get())
        proposals.append(
            {
                "field": field,
                "value": value,
                "why": reason.strip()[:1200]
                + (f" (numbers not in the plan: {', '.join(unsourced)})" if unsourced else ""),
                "source": source.strip()[:200],
                "checks": check,
            }
        )
        # lists of declared words beside the cell: inside it, the disclosure would hold back the
        # whole answer. They name a rule and a decision, never a value of a row.
        adds, removes = check["adds"], check["removes"]
        return Result(
            {"proposed": {"n": len(proposals)}, "valid": True, "adds": adds, "removes": removes},
            words=["valid", "adds", "removes", *adds, *removes],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, words=["noted"],
          title="Take a note")  # fmt: skip
    async def step_note(text: str) -> Result:
        """Note a risk, a missing piece or a check the researcher should make in this step."""
        notes.append(text.strip()[:1200])
        return Result({"noted": {"n": len(notes)}})

    method_context = context(Role.ASSISTANT, stage)
    method_guidance = await guidance.for_review(
        method_context, workspace, "methodologist", _instructions(step, teach, fields)
    )
    method_port = StudyRecordPort(method_context)
    methodologist = Runtime(
        model=stage,
        tools=[step_propose, step_note],
        instructions=method_guidance.instructions,
        record=method_port,
        budget=budget_of(method_context),
        disclosure=CellDisclosure(),
        role=Role.ASSISTANT,
        name=f"design-methodologist-{step}",
        model_settings=stage_settings,
    )
    _finished(
        await run_or_busy(methodologist, stage, text, turn_id=method_guidance.turn_id),
        "methodologist",
    )
    review_skills = {"methodologist": method_guidance.skills}
    finished = method_port.finished

    independent = review is not None and _name(review) != _name(stage)
    if review is not None:
        read = (
            text
            + "\n\nThe methodologist's proposals:\n"
            + json.dumps(
                [{k: p[k] for k in ("field", "value", "why", "source")} for p in proposals]
                + [{"note": n} for n in notes],
                ensure_ascii=False,
                indent=1,
            )
        )
        known_too = numbers(read)

        @tool(
            reads_outcome=False,
            changes_data=False,
            decision=False,
            words=["challenged"],
            title="Question one part of the plan",
        )
        async def step_challenge(target: str, text: str, severity: str) -> Result:
            """Challenge one proposal (target: its field) or the step's output (target: 'step')."""
            if severity not in ("major", "minor"):
                raise Refused("severity is 'major' or 'minor'")
            unsourced = sorted(numbers(text) - known_too)
            challenges.append(
                {
                    "target": target.strip()[:60] or "step",
                    "text": text.strip()[:1200]
                    + (f" (numbers not in the plan: {', '.join(unsourced)})" if unsourced else ""),
                    "severity": severity,
                }
            )
            return Result({"challenged": {"n": len(challenges)}})

        skeptic_context = context(Role.CRITIC, review)
        skeptic_guidance = await guidance.for_review(skeptic_context, workspace, "skeptic", SKEPTIC)
        skeptic_port = StudyRecordPort(skeptic_context)
        skeptic = Runtime(
            model=review,
            tools=[step_challenge],
            instructions=skeptic_guidance.instructions,
            record=skeptic_port,
            budget=budget_of(skeptic_context),
            disclosure=CellDisclosure(),
            role=Role.CRITIC,
            blind=True,
            name=f"design-skeptic-{step}",
            model_settings=review_settings,
        )
        # the skeptic reads what the methodologist's turn made: that turn asked for it
        with caused_by(finished):
            ran = await run_or_busy(skeptic, review, read, turn_id=skeptic_guidance.turn_id)
        _finished(ran, "skeptic")
        finished = skeptic_port.finished or finished
        review_skills["skeptic"] = skeptic_guidance.skills

    return {
        "step": step,
        "proposals": proposals,
        "notes": notes,
        "challenges": challenges,
        "models": {
            "methodologist": _name(stage),
            "skeptic": None if review is None else _name(review),
        },
        "independent": independent,
        "skills": review_skills,
        "plan_hash": service.dry_check.content_hash(protocol),
        "causes": causes,
        "finished": finished,
    }
