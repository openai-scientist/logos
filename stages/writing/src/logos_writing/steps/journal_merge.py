"""S08 Journal Merge: the frozen claims meet the journal profile. Its rules and habits are kept
apart (a rule wins), and they become the writing contract: where each statement goes, how each
part of an argument is written, the moves of each section and the sentence rules. Until the journal
stages supply a measured profile, the generic one is used and has no habits to conflict with."""

from __future__ import annotations

from logos_engine import AskOption, RunContext, StepResult

from logos_writing.journal import homes_of, writing_contract
from logos_writing.steps.common import (
    DECISIONS,
    JOURNAL_CONTRACT,
    PLACEMENT_MAP,
    frame_of,
    profile_of,
    stage_event,
)


def home_of(
    statement_id: str, statement_type: str, sections: list[str], implied: bool
) -> str | None:
    homes = homes_of(statement_id, statement_type, implied)
    return next((s for s in homes if s in sections), None)


def run(ctx: RunContext) -> StepResult:
    profile = profile_of(ctx)
    frame = frame_of(ctx)
    contract = writing_contract(profile)
    sections = [s.section_id for s in profile.sections]
    implied = any(s.type == "implication" for s in frame.statements.values())
    placement = {
        sid: home_of(sid, s.type, sections, implied)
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
    stage_event(
        ctx,
        "contract_merged",
        {
            "profile": profile.profile_id,
            "sections": sections,
            "conflicts": len(contract["conflicts"]),
        },
        summary=f"Writing contract from the {profile.name} profile: {len(sections)} sections",
    )
    return StepResult(
        outputs={
            JOURNAL_CONTRACT: contract,
            PLACEMENT_MAP: {"placement": placement},
            DECISIONS: {"decisions": decisions},
        }
    )
