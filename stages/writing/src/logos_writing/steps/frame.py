"""The writing frame, built beside the argument before its first step: the journal's rules, the
moves and steps of each section and the style, read from the journal profile alone and shown to
the researcher at checkpoint F. No model is called. The researcher may change only what later
steps act on (how the story is told, and three choices of style); the frame is scored again by the
same rules after each change."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext, StepResult

from logos_writing import checkpoints
from logos_writing.checkpoints import Option, Scorecard, rows_from, run_checkpoint
from logos_writing.conventions import (
    Choices,
    apply,
    frame_rows,
    resolved,
    writing_frame,
)
from logos_writing.feedback import Feedback
from logos_writing.journal import PROFILES, JournalProfile
from logos_writing.steps.common import WRITING_FRAME, stage_event

FRAME_SCHEMA = "writing.frame/v1"
QUESTION = (
    "Is this the frame the paper should be written in: the journal's rules, the moves of each "
    "section and the style?"
)


def framed(
    profile: JournalProfile, choices: Choices, settings: Any, option_id: str, label: str
) -> tuple[Option, dict[str, Any]]:
    """The frame under these choices, as a checkpoint's option, with what it holds."""
    values = resolved(profile, choices, settings)
    body = {
        **writing_frame(apply(profile, values), values),
        "chosen": choices.model_dump(mode="json", exclude_none=True),
    }
    card = Scorecard(checkpoint="F", rows=frame_rows(profile, values))
    strategy = "as the profile sets it" if option_id == "built" else "your choices"
    return Option(option_id=option_id, label=label, strategy=strategy, scorecard=card), body


def frame_checkpoint(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    question: str,
    choices: Choices,
    extra: dict[str, tuple[str, Any]] | None = None,
) -> tuple[dict[str, Any], checkpoints.Decision]:
    """Show the frame at a checkpoint and take the researcher's choices: the frame as it stands,
    then, with their edits, the frame again under the edited choices, scored by the same rules.
    ``extra``: other artifacts to read beside it."""
    profile = PROFILES[ctx.settings.journal_profile]

    def build(note: str | None):
        option, body = framed(profile, choices, ctx.settings, "built", "The frame as it stands")
        option.scorecard.checkpoint = key
        return [(option, body)], {WRITING_FRAME: (FRAME_SCHEMA, body), **(extra or {})}

    def edit(held: dict, params: dict):
        before = Choices.model_validate(held["built"].get("chosen", {}))
        after, refused = before.merged(params.get("edits") or {})
        option, body = framed(profile, after, ctx.settings, "edited", "The frame with your choices")
        option.scorecard.checkpoint = key
        option.scorecard.rows += rows_from(refused, "edit-refused", "M")
        return option, body, {WRITING_FRAME: (FRAME_SCHEMA, body), **(extra or {})}

    return run_checkpoint(ctx, feedback, key, question, build, edit=edit)


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    body, decision = frame_checkpoint(ctx, feedback, "F", QUESTION, Choices())
    stage_event(
        ctx,
        "frame_ready",
        {
            "profile": body["profile"]["profile_id"],
            "generic": body["profile"]["generic"],
            "sections": [s["section_id"] for s in body["sections"]],
            "rules": len(body["rules"]),
            "choices": body["values"],
            "approved": decision.approved,
        },
        summary=f"Writing frame from the {body['profile']['name']} profile: "
        f"{len(body['sections'])} sections, told as {body['values']['structure']}",
    )
    return StepResult(
        outputs={WRITING_FRAME: body, **checkpoints.outputs(ctx, feedback, [decision])}
    )
