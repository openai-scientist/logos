"""The independent critic of a design: one run of the SDK on the critic's own model.

The critic reads the Protocol: not the assistant's reasoning, not the researcher's conversation. A
plan is reviewed whole once. After that the critic reads the plan again only when what makes the
main number changed (``logos_design.reviewed``), with the difference made by code and the points
still open (``verify_fixes``). It checks the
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
import re
from typing import Annotated, Any
from uuid import UUID, uuid4

from logos_agent import CellDisclosure, Refused, Result, Role, Runtime, tool
from logos_data import review as shared
from logos_design import own
from logos_design.model import Protocol
from pydantic import Field
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import final_review
from management.workspace.configuration import Critic, critic_of
from management.workspace.design import guidance
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
)

#: a review of the plan that ended in an error
FAILED = "design.critique_failed"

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


_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")


def numbers(text: str) -> set[str]:
    """The numbers a text states, each in one form."""
    return {n.replace(",", ".").rstrip("0").rstrip(".") or "0" for n in _NUMBER.findall(text)}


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
    found = {x.code: x.status for x in (protocol.dry_run.leakage if protocol.dry_run else [])}
    return all(found.get(c) in ("pass", "not_applicable") for c in CHECKED_BY[rule])


def code_saw(protocol: Protocol, rule: str) -> str:
    """What code's own check found of ``rule``, said beside a note on it: the reader weighs the
    critic's doubt against it."""
    items = {x.code: x for x in (protocol.dry_run.leakage if protocol.dry_run else [])}
    said = [f"{c} {items[c].status}: {items[c].detail}" for c in CHECKED_BY.get(rule, ())
            if c in items]  # fmt: skip
    return "; ".join(said)


#: 45 of the 82 notes of a live design were on wording no tool of the study can edit
BY_THE_PLATFORM = (
    "The researcher and the assistant write only `decisions`, `statement`, the reasons in "
    "`deviations` and the `why` of a choice they set. Every other text, name and table is written "
    "by the platform from those: nobody here can reword it. So note no wording; when what the "
    "plan would do is wrong, note that and name the decision that mends it. "
)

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
    + BY_THE_PLATFORM
    + "Write no number the Protocol does not hold. Do not restate what passes. When you have "
    "noted every problem, answer with one short sentence."
)


def protocol_text(protocol: Protocol) -> str:
    """What the critic reads: the Protocol, without any earlier critique."""
    body = protocol.model_dump(mode="json", exclude={"critique"})
    if (written := own.estimator(protocol.decisions)) and body.get("execution"):
        # a live review asked three times which of the two gives the main number
        body["execution"]["run_returns"] = (
            f"the number of the estimator written for this study ({written.id}), which the "
            "platform runs as the main analysis, with its own method beside it"
        )
    outcome = protocol.decisions.outcome or protocol.data.outcome
    for column in body["data"]["columns"]:
        if column["name"] == outcome:  # said once, as the analysis reads it (`outcome_kind`)
            column.pop("kind", None)
    return "Protocol:\n" + json.dumps(body, ensure_ascii=False, indent=1)


async def _critic(app_state, workspace_id: UUID) -> Critic:
    """The critic, or none when its model cannot be used: the review then says so."""
    try:
        return await critic_of(app_state, workspace_id)
    except APIError:
        return Critic(why="missing")


def _finished(outcome) -> None:
    """A critic's turn cut short (the model provider did not answer) is not a review that found
    nothing: it is refused, and ``gave_up`` keeps that it failed."""
    if outcome is None or outcome.status != "done":
        why = getattr(outcome, "reason", None) or getattr(outcome, "status", None)
        raise APIError(
            503,
            "CRITIC_UNAVAILABLE",
            f"The critic's model did not answer to the end ({why}): run it again.",
        )


async def gave_up(
    app_state, workspace_id: UUID, design_id: str, user_id: UUID, error: Exception
) -> str:
    """Keep that a review of the plan, or of its repairs, failed, and refuse it: it can be asked
    for again. From the second in a row, why the plan goes on without one: a limitation it carries,
    never a plan that cannot be locked. A later review still takes its place."""
    if isinstance(error, APIError) and error.code not in ("CRITIC_UNAVAILABLE", "REVIEW_TIMED_OUT"):
        raise error
    why = error.message if isinstance(error, APIError) else type(error).__name__
    async with study_writes(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord.kind)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.object_id == design_id,
                   StudyRecord.kind.in_((FAILED, "design.critique", "design.critique_verified")))
            .order_by(StudyRecord.seq)
        )  # fmt: skip
        failures = shared.failures(
            [*("failed" if kind == FAILED else "done" for kind in rows), "failed"]
        )
        await append_record(
            db, workspace_id, kind=FAILED, actor_kind="platform", actor_user_id=user_id,
            object_id=design_id, object_kind="design.protocol",
            payload={"summary": "The independent review did not finish.", "reason": why},
        )  # fmt: skip
    if not shared.gave_up(failures):
        raise APIError(503, "CRITIC_UNAVAILABLE", f"The review did not finish: {why}") from error
    return f"it was started {failures} times and failed each time: {why}"


def _note_tool(protocol: Protocol, known: set[str], notes: list[dict[str, Any]], prefix: str):
    """``design_critique_note``: what the critic notes goes to ``notes``, ids from ``prefix``."""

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
                "id": f"{prefix}{len(notes) + 1}",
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

    return design_critique_note


async def run_critic(
    app_state, workspace: Workspace, design_id: str, protocol: Protocol, user_id: UUID
) -> dict[str, Any]:
    """Run the critic on the Protocol; returns the items, whether it was independent and the
    critic's model."""
    reviewer = await _critic(app_state, workspace.id)
    critic, name, reason = reviewer.model, reviewer.name, reviewer.why
    text = protocol_text(protocol)
    read = {
        "what": "the Protocol alone: not the assistant's reasoning, not the conversation",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "characters": len(text),
    }
    if reason is not None:
        return {"items": [], "independent": False, "model": name, "reason": reason, "read": read}

    notes: list[dict[str, Any]] = []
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
        tools=[_note_tool(protocol, numbers(text), notes, "critic:")],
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
    out = await final_review.limited(
        lambda: runtime.run(f"[design {design_id}]\n" + text, turn_id=reviewed.turn_id)
    )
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
    "with the items an earlier review raised, each with its answer: `fixed`, with what was "
    "changed, or `answered`, with the evidence that the point does not hold here or that the plan "
    "already covers it. Then comes the Protocol as it is now. For each item, read the "
    "Protocol and call design_fix_check once: resolved only when the Protocol itself now "
    "addresses the problem (a reason alone is not a fix), or, for one `answered`, only when "
    "what the Protocol and its rehearsal hold bears the evidence out: an earlier review may have "
    "been wrong. Say because of what, in one sentence "
    "that points at the part of the Protocol. An item may carry the earlier "
    "check that found it resolved: keep that verdict unless the part of the Protocol it pointed "
    "at changed or now says otherwise, and when you overturn it, say what changed. Do not hold "
    "a fix to a standard the item did not raise. "
)
NOTHING_NEW = "Raise no new item."
#: Said when what makes the main number changed after the review: this check takes the place of a
#: second one. A live design was reviewed nine times, each time whole, often for a change beside it.
CHANGED = (
    "What makes the main number changed since the plan was reviewed. The difference, made by code, "
    "stands before the Protocol: each part as it was and as it is. Read it against the whole "
    "Protocol: does the change let a column leak, answer another question, or bend the main "
    "number? Call design_critique_note once for each problem the change brought in, and for "
    "anything that breaks one of these rules, whether or not it changed (level_one): "
    + "; ".join(f"{k}: {v}" for k, v in LEVEL_ONE.items())
    + ". Raise nothing else. verdict is 'fix' when leaving it could change the answer, else "
    "'limit'. An item with the answer `limit` was kept as a limitation, one with `none given` has "
    "no answer yet: resolved when the Protocol no longer has the problem. "
    + BY_THE_PLATFORM
    + "Finding nothing new is a full check."
)


async def verify_fixes(
    app_state,
    workspace: Workspace,
    design_id: str,
    protocol: Protocol,
    items: list[dict[str, Any]],
    user_id: UUID,
    change: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Ask the critic whether each item is settled in the Protocol now and, with ``change`` (each
    part of the main number as it was and as it is), what that change brought in. Returns
    ``checks`` by item id, the new ``items``, whether it was independent, and the model."""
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
    body = protocol_text(protocol)
    notes: list[dict[str, Any]] = []
    tools = [design_fix_check]
    if change is not None:
        differs = "The difference in the main part:\n" + (
            json.dumps(change, ensure_ascii=False, indent=1) if change
            else "The earlier review kept no copy of the plan it read: read the main part whole."
        )  # fmt: skip
        body = f"{differs}\n\n{body}"
        tools.append(_note_tool(protocol, numbers(body), notes, f"critic:{uuid4().hex[:12]}:"))
    reviewed = await guidance.for_review(
        context, workspace, "critic",
        FIX_INSTRUCTIONS + (NOTHING_NEW if change is None else CHANGED),
    )  # fmt: skip
    runtime = Runtime(
        model=critic,
        tools=tools,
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
        await final_review.limited(
            lambda: runtime.run(
                f"[design {design_id}]\nPoints to check:\n{listed}\n\n{body}",
                turn_id=reviewed.turn_id,
            )
        )
    )
    return {
        "checks": checks,
        "items": notes,
        "independent": True,
        "model": name,
        "skills": {"critic": reviewed.skills},
    }
