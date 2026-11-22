"""S08 The join: the writing frame meets the locked argument. The journal's rules and habits are
kept apart (a rule wins), and they become the writing contract: where each statement goes, how each
part of an argument is written, the moves of each section and the sentence rules. Until the journal
stages supply a measured profile, the generic one is used and has no habits to conflict with.

Code then checks that the frame and the argument fit (``conventions.join_findings``) and shows the
check at checkpoint J. The researcher may change the frame's choices there, without the argument
being built again: what they change is only how the paper is told and styled."""

from __future__ import annotations

from typing import Any

from logos_engine import AskOption, RunContext, StepResult

from logos_writing import checkpoints
from logos_writing.checkpoints import rows_from, run_checkpoint
from logos_writing.conventions import (
    Choices,
    coverage,
    frame_rows,
    join_findings,
    join_rows,
    resolved,
)
from logos_writing.feedback import Feedback
from logos_writing.journal import (
    PROFILES,
    homes_of,
    settled_deviations,
    use_bounds,
    writing_contract,
)
from logos_writing.steps.common import (
    DECISIONS,
    JOIN_REPORT,
    JOURNAL_CONTRACT,
    PLACEMENT_MAP,
    WRITING_FRAME,
    cards_of,
    chosen,
    frame_of,
    profile_of,
    stage_event,
)
from logos_writing.steps.frame import FRAME_SCHEMA, framed

JOIN_SCHEMA = "writing.join/v1"
QUESTION = (
    "Do the writing frame and the locked argument fit: every statement with a section, every "
    "move with something to carry?"
)


def home_of(
    statement_id: str,
    statement_type: str,
    sections: list[str],
    implied: bool,
    bounds: tuple[str, ...] = (),
    settled: set[str] | frozenset[str] = frozenset(),
) -> str | None:
    homes = homes_of(statement_id, statement_type, implied, bounds, settled)
    return next((s for s in homes if s in sections), None)


def join_checkpoint(
    ctx: RunContext, feedback: Feedback, findings: list[dict[str, Any]]
) -> tuple[dict[str, Any], checkpoints.Decision]:
    """Show the join's check and take the researcher's decision: the frame as it stands, or with
    the choices they change here. The check is the same whichever is taken: the choices change
    how the paper is told, never where a statement goes."""
    base = PROFILES[ctx.settings.journal_profile]

    def held_as(choices: Choices, option_id: str, label: str, refused: list[str]):
        option, body = framed(base, choices, ctx.settings, option_id, label)
        values = resolved(base, choices, ctx.settings)
        allowed = [r for r in frame_rows(base, values) if r.rule == "choices-allowed"]
        rows = join_rows(findings) + allowed
        option.scorecard.checkpoint = "J"
        option.scorecard.rows = rows + (rows_from(refused, "edit-refused", "M") if refused else [])
        report = {
            "findings": findings,
            "coverage": coverage(findings),
            "chosen": choices.model_dump(mode="json", exclude_none=True),
            "values": values,
        }
        artifacts = {JOIN_REPORT: (JOIN_SCHEMA, report), WRITING_FRAME: (FRAME_SCHEMA, body)}
        return option, report, artifacts

    def build(note: str | None):
        option, report, artifacts = held_as(chosen(ctx), "built", "The frame as it stands", [])
        return [(option, report)], artifacts

    def edit(held: dict, params: dict):
        before = Choices.model_validate(held["built"].get("chosen", {}))
        after, refused = before.merged(params.get("edits") or {})
        return held_as(after, "edited", "The frame with your choices", refused)

    return run_checkpoint(ctx, feedback, "J", QUESTION, build, edit=edit)


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    profile = profile_of(ctx)
    frame = frame_of(ctx)
    contract = writing_contract(profile)
    sections = [s.section_id for s in profile.sections]
    implied = any(s.type == "implication" for s in frame.statements.values())
    bounds = use_bounds(frame.statements)
    settled = settled_deviations(frame.evidence.pkg)
    placement = {
        sid: home_of(sid, s.type, sections, implied, bounds, settled)
        for sid, s in frame.statements.items()
        if not (s.type == "hypothesis" and s.status == "deferred")
    }
    decisions = []
    if contract["conflicts"]:
        answer = ctx.ask(
            f"Approve the writing contract for {profile.name}?",
            [
                AskOption(id="ok", label="Approve: the journal's rules win over its habits"),
                AskOption(id="habits", label="Follow the habits where they conflict"),
            ],
            "ok",
            "; ".join(f"{c['rule']}: the rule and the habit differ" for c in contract["conflicts"]),
        )
        decisions.append({"stop": "K08", "answer": answer.option_id, "by": answer.by})
    findings = join_findings(profile, frame.statements, placement, len(cards_of(ctx)))
    report, j = join_checkpoint(ctx, feedback, findings)
    decisions.append({"stop": "J", "answer": j.option_id, "by": j.by, "approved": j.approved})
    counts = report["coverage"]
    stage_event(
        ctx,
        "contract_merged",
        {
            "profile": profile.profile_id,
            "sections": sections,
            "conflicts": len(contract["conflicts"]),
            "coverage": counts,
        },
        summary=f"Writing contract from the {profile.name} profile: {len(sections)} sections; "
        f"the frame and the argument: {counts['passed']} checks pass, "
        f"{counts['failed_hard']} fail, {counts['to_look_at']} to look at",
    )
    return StepResult(
        outputs={
            JOURNAL_CONTRACT: contract,
            PLACEMENT_MAP: {"placement": placement},
            JOIN_REPORT: report,
            DECISIONS: {"decisions": decisions},
            **checkpoints.outputs(ctx, feedback, [j]),
        }
    )
