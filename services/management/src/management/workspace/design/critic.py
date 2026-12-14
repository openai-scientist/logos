"""The independent critic of a design (step B6): one run of the SDK on the critic's own model.

The critic reads the Protocol alone: not the assistant's reasoning, not the researcher's
conversation, not an earlier critique. It checks the design against REFORMS modules 5 to 7, the
items of a statistical analysis plan, the leakage checklist L1 to L3 and each deviation from the
standard, and notes each problem with ``design_critique_note``. It changes nothing: each note
waits for the researcher, who fixes it at its step or accepts it as a limit with a reason. A note
is blocking only when it names a rule of level 1 (the rules code enforces and no deviation may
change) that code's own check of the Protocol does not show holding (``holds``): the critic finds
what to look at, code decides what stops. A note on a rule code saw holding waits for the
researcher like any other. A number the Protocol does not hold is flagged, not trusted.

With no critic model, or the assistant's own, nothing runs and the design carries "not reviewed
independently" (EX-ED-15), as the data stage's verification does. The run is traced in the design
Workspace's record and booked like any turn."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from uuid import UUID

from logos_agent import CellDisclosure, Mode, Refused, Result, Role, Runtime, tool
from logos_design.model import Protocol

from management.core.errors import APIError
from management.workspace.design import guidance
from management.workspace.design.models import env_configured, platform_model
from management.workspace.models import Workspace
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
    check_api,
    critic_for,
    model_for,
    settings_for,
)

#: The level 1 rules a note may name to block a submission (ED spec, section 11).
LEVEL_ONE = {
    "time_order": "Data in time order is split by time.",
    "units_whole": "A unit with several rows stays on one side of every split.",
    "learning_in_folds": "Every step that learns from data runs inside the folds.",
    "baseline": "A comparison or a prediction has a baseline.",
    "rule_before_results": "The decision rule is fixed before any result.",
    "no_leaking_columns": "No forbidden column or column measured after the outcome is used.",
}  #: What code checks of each level 1 rule: the dry run's leakage items that read it.
CHECKED_BY = {
    "time_order": ("L3.1",),
    "units_whole": ("L3.2",),
    "learning_in_folds": ("L1.1", "L1.2"),
    "no_leaking_columns": ("L2",),
}


def holds(protocol: Protocol, rule: str) -> bool:
    """Whether code's own check shows ``rule`` holding in ``protocol``: its leakage items of the
    dry run passed (or do not apply: the data stage declared nothing they read), the matrix has
    a baseline, the decision rule is written in the Protocol, which is locked before any run."""
    if rule == "baseline":
        return any(c.role == "baseline" for c in protocol.matrix)
    if rule == "rule_before_results":
        return bool(protocol.analysis.rule.text.strip())
    found = {x.code: x.status for x in (protocol.dry_run.leakage if protocol.dry_run else [])}
    return all(found.get(c) in ("pass", "not_applicable") for c in CHECKED_BY[rule])


def code_saw(protocol: Protocol, rule: str) -> str:
    """What code's own check found of ``rule``, said beside a note on it: the reader weighs the
    critic's doubt against it."""
    items = {x.code: x for x in (protocol.dry_run.leakage if protocol.dry_run else [])}
    said = [f"{c} {items[c].status}: {items[c].detail}" for c in CHECKED_BY.get(rule, ())
            if c in items]  # fmt: skip
    return "; ".join(said)


INSTRUCTIONS = (
    "You are the independent critic of an experiment design for quantitative research on "
    "tabular data, on another model than the assistant who helped design it. You read only the "
    "Protocol below. Check it against: REFORMS modules 5 to 7 (models, baseline, validation and "
    "leakage, metrics and uncertainty), the items of a statistical analysis plan (estimand, "
    "decision rule with the smallest difference that matters, multiplicity, sensitivity "
    "analyses, missing data, sample size and precision), the leakage checklist (L1.1 to L3.3) "
    "read in the dry run, and each deviation from the standard with its reason. For each "
    "problem call design_critique_note once: ref (the source, such as 'REFORMS 5c' or 'SAP 12'), "
    "text (what is wrong and why, in plain English, two sentences at most), verdict ('fix' if "
    "the design should change, 'limit' if it may stand as a stated limitation), and level_one "
    "only when it breaks one of these rules: "
    + "; ".join(f"{k}: {v}" for k, v in LEVEL_ONE.items())
    + ". Write no number the Protocol does not hold. Do not restate what passes. When you have "
    "noted every problem, answer with one short sentence."
)
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")


def _name(model: Any) -> str:
    name = getattr(model, "model", None)
    return name if isinstance(name, str) else type(model).__name__


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".").rstrip("0").rstrip(".") or "0" for n in _NUMBER.findall(text)}


def protocol_text(protocol: Protocol) -> str:
    """What the critic reads: the Protocol, without any earlier critique."""
    body = protocol.model_dump(mode="json", exclude={"critique"})
    return "Protocol:\n" + json.dumps(body, ensure_ascii=False, indent=1)


async def _models(app_state):
    """The critic's model, the assistant's (to refuse a critic on the same model) and the critic's
    settings: the server's LOGOS_AGENT_* models, else the Platform's review and stage profiles."""
    if getattr(app_state, "workspace_models", None) is None and not env_configured():
        critic = await platform_model(app_state, Role.CRITIC)
        assistant = await platform_model(app_state, Role.ASSISTANT)
        if critic is None:
            return None, None, None
        return critic.model(), assistant.model() if assistant else None, critic.settings()
    try:
        await check_api(app_state, Role.CRITIC)
        critic = critic_for(app_state)
    except APIError:
        critic = None
    try:
        assistant = model_for(app_state, Role.ASSISTANT)
    except APIError:
        assistant = None
    return critic, assistant, settings_for(app_state, Role.CRITIC)


def _finished(outcome) -> None:
    """A critic's turn cut short (the model provider did not answer) is not a review that found
    nothing: it is refused, and nothing is recorded or counted against the budget."""
    if outcome is None or outcome.status != "done":
        raise APIError(
            503,
            "CRITIC_UNAVAILABLE",
            "The critic's model did not answer to the end: run it again.",
        )


async def run_critic(
    app_state, workspace: Workspace, design_id: str, protocol: Protocol, user_id: UUID
) -> dict[str, Any]:
    """Run the critic on the Protocol; returns the items, whether it was independent and the
    critic's model."""
    critic, assistant, settings = await _models(app_state)
    reason = "missing" if critic is None else None
    if critic is not None and assistant is not None and _name(assistant) == _name(critic):
        reason = "same_model"
    name = None if critic is None else _name(critic)
    text = protocol_text(protocol)
    read = {
        "what": "the Protocol alone: not the assistant's reasoning, not the conversation",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "characters": len(text),
    }
    if reason is not None:
        return {"items": [], "independent": False, "model": name, "reason": reason, "read": read}

    known = _numbers(text)
    notes: list[dict[str, Any]] = []

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["noted"],
        title="Ghi một góp ý phản biện",
    )
    async def design_critique_note(
        ref: str, text: str, verdict: str, level_one: str | None = None
    ) -> Result:
        """Note one problem of the design: the source it breaks (ref), what is wrong (text),
        'fix' or 'limit' (verdict), and the level 1 rule it breaks, if any (level_one)."""
        if verdict not in ("fix", "limit"):
            raise Refused("verdict is 'fix' or 'limit'")
        if level_one is not None and level_one not in LEVEL_ONE:
            raise Refused("level_one is one of: " + ", ".join(LEVEL_ONE))
        unsourced = sorted(_numbers(text) - known)
        saw = code_saw(protocol, level_one) if level_one and holds(protocol, level_one) else ""
        notes.append(
            {
                "id": f"critic:{len(notes) + 1}",
                "source": "critic",
                "ref": ref.strip()[:80] or "Critic",
                "text": text.strip()[:1200]
                + (f" (numbers not in the Protocol: {', '.join(unsourced)})" if unsourced else "")
                + (f" (Code's own check: {saw}.)" if saw else ""),
                "verdict": verdict,
                "blocking": level_one is not None and not holds(protocol, level_one),
            }
        )
        return Result({"noted": {"n": len(notes)}})

    context = WorkspaceContext(
        app_state=app_state,
        workspace_id=workspace.id,
        study_id=workspace.project_id,
        kind="design",
        user_id=user_id,
        role=str(Role.CRITIC),
        model=name or "none",
        design_id=design_id,
    )
    reviewed = await guidance.for_review(context, workspace, "critic", INSTRUCTIONS)
    runtime = Runtime(
        model=critic,
        tools=[design_critique_note],
        instructions=reviewed.instructions,
        record=StudyRecordPort(context),
        budget=budget_of(context),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        role=Role.CRITIC,
        blind=True,
        name="design-critic",
        model_settings=settings,
    )
    # the design's id opens the text, so the screen finds this design's critic among the turns
    out = await runtime.run(f"[design {design_id}]\n" + text, turn_id=reviewed.turn_id)
    _finished(out)
    return {
        "items": notes,
        "independent": True,
        "model": name,
        "text": (out.output or "")[:2000] if out is not None else "",
        "design_id": design_id,
        "read": read,
        "skills": {"critic": reviewed.skills},
    }


FIX_INSTRUCTIONS = (
    "You check fixes to a design for tabular research, as an independent reviewer. The text opens "
    "with the items an earlier review raised that the researcher now says are fixed, each with "
    "what they say they changed, then the Protocol as it is now. For each item, read the "
    "Protocol and call design_fix_check once: resolved only when the Protocol itself now "
    "addresses the problem (a reason alone is not a fix); say because of what, in one sentence "
    "that points at the part of the Protocol. Raise no new item. An item may carry the earlier "
    "check that found it resolved: keep that verdict unless the part of the Protocol it pointed "
    "at changed or now says otherwise, and when you overturn it, say what changed. Do not hold "
    "a fix to a standard the item did not raise."
)


async def verify_fixes(
    app_state,
    workspace: Workspace,
    design_id: str,
    protocol: Protocol,
    items: list[dict[str, Any]],
    user_id: UUID,
) -> dict[str, Any]:
    """Ask the critic whether each item the researcher marked fixed is fixed in the Protocol now.
    Returns ``checks`` by item id, whether it was independent, and the model."""
    critic, assistant, settings = await _models(app_state)
    reason = "missing" if critic is None else None
    if critic is not None and assistant is not None and _name(assistant) == _name(critic):
        reason = "same_model"
    name = None if critic is None else _name(critic)
    if reason is not None:
        return {"checks": {}, "independent": False, "model": name, "reason": reason}
    wanted = {i["id"] for i in items}
    checks: dict[str, dict[str, Any]] = {}

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["checked"],
        title="Kiểm một mục đã sửa",
    )
    async def design_fix_check(item_id: str, resolved: bool, because: str) -> Result:
        """Say whether one item marked fixed is fixed in the Protocol now (resolved), and
        because of what, pointing at the part of the Protocol."""
        if item_id not in wanted:
            raise Refused("check one of: " + ", ".join(sorted(wanted)))
        checks[item_id] = {"resolved": bool(resolved), "why": because.strip()[:600]}
        return Result({"checked": {"n": len(checks)}})

    context = WorkspaceContext(
        app_state=app_state,
        workspace_id=workspace.id,
        study_id=workspace.project_id,
        kind="design",
        user_id=user_id,
        role=str(Role.CRITIC),
        model=name or "none",
        design_id=design_id,
    )
    reviewed = await guidance.for_review(context, workspace, "critic", FIX_INSTRUCTIONS)
    runtime = Runtime(
        model=critic,
        tools=[design_fix_check],
        instructions=reviewed.instructions,
        record=StudyRecordPort(context),
        budget=budget_of(context),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        role=Role.CRITIC,
        blind=True,
        name="design-critic-fixes",
        model_settings=settings,
    )
    listed = json.dumps(
        [
            {
                "item": i["id"],
                "problem": i["text"],
                "what changed": i["reason"],
                **({"earlier check": i["earlier"]} if i.get("earlier") else {}),
            }
            for i in items
        ],
        ensure_ascii=False,
        indent=1,
    )
    _finished(
        await runtime.run(
            f"[design {design_id}]\nFixes to check:\n{listed}\n\n" + protocol_text(protocol),
            turn_id=reviewed.turn_id,
        )
    )
    return {
        "checks": checks,
        "independent": True,
        "model": name,
        "skills": {"critic": reviewed.skills},
    }
