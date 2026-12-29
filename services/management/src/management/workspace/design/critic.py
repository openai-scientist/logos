"""The independent critic of a design: one run of the SDK on the critic's own model.

The critic reads the Protocol, and from the second review on the notes of the earlier ones with
their answers: not the assistant's reasoning, not the researcher's conversation. It checks the
design against REFORMS modules 5 to 7, the items of a statistical analysis plan, the leakage
checklist L1 to L3 and each deviation from the standard, and notes each problem with
``design_critique_note``. It changes nothing: each note waits for the researcher, who fixes it at
its step or accepts it as a limit with a reason. A note is blocking only when it names a rule of
level 1 (the rules code enforces and no deviation may change) that code's own check of the Protocol
does not show holding (``holds``): the critic finds what to look at, code decides what stops. A
note on a rule code saw holding waits for the researcher like any other. A number the Protocol does
not hold is flagged, not trusted.

With no critic model, or the assistant's own, nothing runs and the design carries "not reviewed
independently", as the data stage's verification does. The run is traced in the design
Workspace's record and booked like any turn."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any
from uuid import UUID

from logos_agent import CellDisclosure, Refused, Result, Role, Runtime, tool
from logos_design.model import Protocol
from pydantic import Field

from management.core.errors import APIError
from management.workspace.configuration import Critic, critic_of
from management.workspace.design import guidance
from management.workspace.design.review import numbers
from management.workspace.model_errors import ended, run_or_busy
from management.workspace.models import Workspace
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
)

#: The level 1 rules a note may name to block a submission.
LEVEL_ONE = {
    "time_order": "Data in time order is split by time.",
    "units_whole": "A unit with several rows stays on one side of every split.",
    "learning_in_folds": "Every step that learns from data runs inside the folds.",
    "baseline": "A prediction or a comparison of models has a baseline.",
    "rule_before_results": "The decision rule is fixed before any result.",
    "no_leaking_columns": "No forbidden column or column measured after the outcome is used.",
}
#: The question types whose matrix holds a baseline, as code's own checklist reads it.
NEEDS_BASELINE = ("predict", "compare_methods", "ablation", "forecast")
#: What code checks of each level 1 rule: the dry run's leakage items that read it.
CHECKED_BY = {
    "time_order": ("L3.1",),
    "units_whole": ("L3.2",),
    "learning_in_folds": ("L1.1", "L1.2"),
    "no_leaking_columns": ("L2",),
}


def _read_in_plan(protocol: Protocol) -> dict[str, tuple[str, str]]:
    """The leakage items of an exploration, read off its plan. It fits no model and splits no row,
    so it has no dry run to read them from: every doubt of the critic then stopped it, with no
    step that could clear it."""
    used = {row.column for row in protocol.variables if row.use in ("feature", "adjust", "group")}
    late = sorted(
        c.name
        for c in protocol.data.columns
        if c.name in used and (c.forbidden or c.measured_after_outcome)
    )
    no_model = "not_applicable", "An exploration fits no model."
    no_split = "An exploration splits no rows: it reads those open to it."
    unit = (
        ""
        if protocol.data.constrained("split_by_group")
        else " If a column names the same unit in several rows, say so in Data preparation"
    )
    return {
        "L1.1": no_model,
        "L1.2": no_model,
        "L2": ("fail", f"Variables that may hold the answer: {', '.join(late)}.")
        if late
        else ("pass", "No column measured after the outcome is used."),
        "L3.1": ("not_applicable", no_split),
        "L3.2": ("not_applicable", no_split + unit),
    }


def _leakage(protocol: Protocol) -> dict[str, tuple[str, str]]:
    if protocol.dry_run is None and protocol.question_type == "explore":
        return _read_in_plan(protocol)
    items = protocol.dry_run.leakage if protocol.dry_run else []
    return {x.code: (x.status, x.detail) for x in items}


def holds(protocol: Protocol, rule: str) -> bool:
    """Whether code's own check shows ``rule`` holding in ``protocol``: its leakage items of the
    dry run passed (or do not apply: the data stage declared nothing they read), the matrix has
    a baseline, the decision rule is written in the Protocol, which is locked before any run."""
    if rule == "baseline":
        if protocol.question_type not in NEEDS_BASELINE:
            return True  # a comparison of groups is read against its own second group
        return any(c.role == "baseline" for c in protocol.matrix)
    if rule == "rule_before_results":
        return bool(protocol.analysis.rule.text.strip())
    found = _leakage(protocol)
    return all(found.get(c, ("",))[0] in ("pass", "not_applicable") for c in CHECKED_BY[rule])


def code_saw(protocol: Protocol, rule: str) -> str:
    """What code's own check found of ``rule``, said beside a note on it: the reader weighs the
    critic's doubt against it."""
    items = _leakage(protocol)
    said = [f"{c} {items[c][0]}: {items[c][1]}" for c in CHECKED_BY.get(rule, ()) if c in items]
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
    "text (what is wrong for their answer and why, two sentences at most), verdict ('fix' if "
    "leaving it could change the answer or how far it can be trusted: say the one change that "
    "mends it; 'limit' for anything else worth knowing). Start with what could change the answer "
    "most, and look for an explanation of the expected result the plan cannot tell apart. Give "
    "level_one "
    "only when it breaks one of these rules: "
    + "; ".join(f"{k}: {v}" for k, v in LEVEL_ONE.items())
    # a live plan dropped illness severity from its main number on "exclude any not known before"
    + ". Weigh both sides of a comparison of groups nobody drew: leaving out a column that says "
    "why a case was chosen bends the answer for certain, while one noted at about the same time "
    "bends it only if the choice had already moved it. So for doubt about its hour ask for the "
    "limitation and the comparison without it beside, never for its removal; what is known to "
    "come later, or from the choice itself, does go. "
    "Write no number the Protocol does not hold. Do not restate what passes. When you have "
    "noted every problem, answer with one short sentence."
)


#: Said to a review that is not the first of its design. A live design was reviewed six times,
#: each time by a reader who had not seen the notes before, and came back to the plan it had.
AGAIN = (
    " This design was reviewed before: the text ends with the notes of those reviews and how each "
    "was answered. Judge the Protocol as it is now. A note answered with a reason that holds, or "
    "kept as a limitation, is settled: do not say it again in other words. Raise an old note only "
    "when the Protocol shows its answer does not hold, and say what shows it. Otherwise note what "
    "the changes since brought in, and anything that breaks a level one rule, whether or not it "
    "was seen before. When the plan has since fixed what a note kept as a limitation says, call "
    "design_note_gone for it. Finding nothing new is a full review: then say so in one sentence."
)


def protocol_text(protocol: Protocol) -> str:
    """What the critic reads: the Protocol, without any earlier critique."""
    body = protocol.model_dump(mode="json", exclude={"critique"})
    return "Protocol:\n" + json.dumps(body, ensure_ascii=False, indent=1)


async def _critic(app_state, workspace_id: UUID) -> Critic:
    """The critic, or none when its model cannot be used: the review then says so."""
    try:
        return await critic_of(app_state, workspace_id)
    except APIError:
        return Critic(why="missing")


def _finished(outcome) -> None:
    """A critic's turn cut short (the model provider did not answer) is not a review that found
    nothing: it is refused, and nothing is recorded or counted against the budget."""
    if outcome is None or ended(outcome)[0] != "done":
        raise APIError(
            503,
            "CRITIC_UNAVAILABLE",
            "The critic's model did not answer to the end: run it again.",
        )


async def run_critic(
    app_state,
    workspace: Workspace,
    design_id: str,
    protocol: Protocol,
    user_id: UUID,
    told: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the critic on the Protocol; returns the items, whether it was independent and the
    critic's model. ``told``: the notes of the reviews before this one, with their answers."""
    reviewer = await _critic(app_state, workspace.id)
    critic, name, reason = reviewer.model, reviewer.name, reviewer.why
    text = protocol_text(protocol)
    known = numbers(text)
    if told:
        text += "\n\nNotes of the reviews before this one, with their answers:\n" + json.dumps(
            told, ensure_ascii=False, indent=1
        )
    read = {
        "what": "the Protocol, and the notes of earlier reviews with their answers: not the "
        "conversation"
        if told
        else "the Protocol alone: not the assistant's reasoning, not the conversation",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "characters": len(text),
    }
    if reason is not None:
        return {"items": [], "independent": False, "model": name, "reason": reason, "read": read}

    notes: list[dict[str, Any]] = []
    gone: list[str] = []
    limits = {note["id"] for note in told or [] if note["answer"] == "limit"}

    @tool(reads_outcome=False, changes_data=False, decision=False, words=["gone"],
          title="Drop a limitation that was repaired")  # fmt: skip
    async def design_note_gone(note_id: str) -> Result:
        """Say that the Protocol no longer has the limitation an earlier note named."""
        if note_id not in limits:
            raise Refused("name one of: " + (", ".join(sorted(limits)) or "none is kept"))
        gone.append(note_id)
        return Result({"gone": note_id})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["noted"],
        title="Record a point of the review",
    )
    async def design_critique_note(
        ref: str,
        text: str,
        verdict: Annotated[str, Field(json_schema_extra={"enum": ["fix", "limit"]})],
        level_one: Annotated[
            str | None, Field(json_schema_extra={"enum": [*LEVEL_ONE, None]})
        ] = None,
    ) -> Result:
        """Note one problem of the design: the source it breaks (ref), what is wrong (text),
        'fix' or 'limit' alone (verdict; what would fix it goes in text), and the level 1 rule
        it breaks, if any (level_one)."""
        if verdict not in ("fix", "limit"):
            raise Refused("verdict is 'fix' or 'limit'")
        if level_one is not None and level_one not in LEVEL_ONE:
            raise Refused("level_one is one of: " + ", ".join(LEVEL_ONE))
        unsourced = sorted(numbers(text) - known)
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
    reviewed = await guidance.for_review(
        context, workspace, "critic", INSTRUCTIONS + (AGAIN if told else "")
    )
    runtime = Runtime(
        model=critic,
        tools=[design_critique_note, *([design_note_gone] if limits else [])],
        instructions=reviewed.instructions,
        record=StudyRecordPort(context),
        budget=budget_of(context),
        disclosure=CellDisclosure(),
        role=Role.CRITIC,
        blind=True,
        name="design-critic",
        model_settings=reviewer.settings,
    )
    # the design's id opens the text, so the screen finds this design's critic among the turns
    out = await run_or_busy(
        runtime, critic, f"[design {design_id}]\n" + text, turn_id=reviewed.turn_id
    )
    _finished(out)
    return {
        "items": notes,
        "gone": gone,
        "independent": True,
        "model": name,
        "text": (out.output or "")[:2000] if out is not None else "",
        "design_id": design_id,
        "read": read,
        "skills": {"critic": reviewed.skills},
    }


FIX_INSTRUCTIONS = (
    "You check fixes to a design for tabular research, as an independent reviewer. The text opens "
    "with the items an earlier review raised, each with its answer: `fixed`, with what was "
    "changed, or `answered`, with the evidence that the point does not hold here or that the plan "
    "already covers it. Then comes the Protocol as it is now. For each item, read the "
    "Protocol and call design_fix_check once: resolved only when the Protocol itself now "
    "addresses the problem (a reason alone is not a fix), or, for one `answered`, only when "
    "what the Protocol and its rehearsal hold bears the evidence out: an earlier review may have "
    "been wrong. Say because of what, in one sentence "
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
    reviewer = await _critic(app_state, workspace.id)
    critic, name, reason = reviewer.model, reviewer.name, reviewer.why
    if reason is not None:
        return {"checks": {}, "independent": False, "model": name, "reason": reason}
    wanted = {i["id"] for i in items}
    checks: dict[str, dict[str, Any]] = {}

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["checked"],
        title="Check a repaired point",
    )
    async def design_fix_check(item_id: str, resolved: bool, because: str) -> Result:
        """Say whether one item is settled in the Protocol now (resolved): fixed, or, for one
        answered, borne out by what the Protocol holds; and because of what,
        pointing at the part of the Protocol."""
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
        role=Role.CRITIC,
        blind=True,
        name="design-critic-fixes",
        model_settings=reviewer.settings,
    )
    listed = json.dumps(
        [
            {
                "item": i["id"],
                "problem": i["text"],
                "answer": i["answer"],
                "reason": i["reason"],
                **({"earlier check": i["earlier"]} if i.get("earlier") else {}),
            }
            for i in items
        ],
        ensure_ascii=False,
        indent=1,
    )
    _finished(
        await run_or_busy(
            runtime,
            critic,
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
