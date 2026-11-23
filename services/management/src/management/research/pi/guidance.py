"""`inputs.params.guidance`: the research lead brief for an engine, rebuilt at each stage start."""

from logos_contract import OpenRequestInput
from logos_contract.runs import GUIDANCE_MAX_CHARS, GUIDANCE_MAX_LINES, validate_guidance
from sqlalchemy import select

from management.research.models import PiConsultation, PiNote
from management.research.pi.obligations import guidance_line, open_request, targeted_at

MAX_LINES = GUIDANCE_MAX_LINES
MAX_CHARS = GUIDANCE_MAX_CHARS
HANDOFF_STATUSES = ("decided", "applied", "endorsed")


def _clip(prefix: str, text: str) -> str:
    return f"{prefix}{text}".strip()[:MAX_CHARS]


async def build_guidance(db, run, stage_key) -> list[str]:
    # The case (`params.case`) carries the aim and the charter; only run-time guidance is here.
    lines: list[str] = []
    # Most important first: the lines past MAX_LINES are dropped from the end.
    directives = list(
        await db.scalars(
            select(PiNote.text)
            .where(PiNote.research_run_id == run.id, PiNote.kind == "directive")
            .order_by(PiNote.created_at.desc())
            .limit(5)
        )
    )
    lines += [_clip("Directive: ", text) for text in reversed(directives)]
    # Newest first: an older hand-off is not guidance any more.
    results = await db.scalars(
        select(PiConsultation.result)
        .where(
            PiConsultation.research_run_id == run.id,
            PiConsultation.status.in_(HANDOFF_STATUSES),
            PiConsultation.result.is_not(None),
        )
        .order_by(PiConsultation.decided_at.desc())
    )
    for result in results:
        handoff = result.get("handoff") or []
        if handoff:
            lines += [_clip("Handoff: ", text) for text in handoff[:5]]
            break
    # A risk is a pointer line; its full text travels in `inputs.open_requests`, so the pointers
    # come first and the other lines fill what is left of the limit.
    risks = [guidance_line(item) for item in open_items(run, stage_key)]
    return (lines[: max(0, MAX_LINES - len(risks))] + risks)[:MAX_LINES]


def open_items(run, stage_key) -> list:
    return [item for item in targeted_at(run, stage_key) if item.status != "controlled"]


def open_requests(run, stage_key) -> list[OpenRequestInput]:
    """Every obligation of the stage that is not controlled, as the typed record it reads whole."""
    return [open_request(item) for item in open_items(run, stage_key)]


def with_guidance(inputs, lines: list[str], requests: list[OpenRequestInput] | None = None):
    """Replace, never append: a send-back copies the earlier stage's params. The lines are checked
    against the contract here, so a bad shape fails at the Platform and never inside a stage."""
    params = {key: value for key, value in inputs.params.items() if key != "guidance"}
    if lines:
        params["guidance"] = validate_guidance(lines)
    return inputs.model_copy(update={"params": params, "open_requests": requests or []})
