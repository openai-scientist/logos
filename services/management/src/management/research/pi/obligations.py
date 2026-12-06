"""Obligations: a risk accepted at one stage that a later stage must control.

They live in `research_runs.obligations` (a list of contract `Obligation` dicts). The Platform
creates them when a stage is accepted over blocking findings, and `build_guidance` tells the
engine about the open ones.
"""

import logging

from logos_contract import FindingKind, Obligation, OpenRequestInput

from management.research.pi.findings import ReviewUnreadable, hypothesis_id, latest_review

logger = logging.getLogger(__name__)

#: The most of a risk that the pointer line of the guidance shows; the full text is a typed
#: open request.
POINTER_EXCERPT = 200
#: The target of an obligation that comes from the last stage.
CLOSE_TARGET = "close"


def load(run) -> list[Obligation]:
    return [Obligation.model_validate(item) for item in run.obligations or []]


def store(run, obligations: list[Obligation]) -> None:
    run.obligations = [item.model_dump(mode="json") for item in obligations]


def targeted_at(run, stage_key) -> list[Obligation]:
    return [item for item in load(run) if item.target_stage_key == stage_key]


def apply_checks(run, stage_key, checks, consultation_id) -> None:
    """Record the PI's reading of the obligations that target `stage_key`.

    An id the run does not hold, or one aimed at another stage, is ignored with a warning.
    """
    if not checks:
        return
    obligations = load(run)
    by_id = {item.obligation_id: item for item in obligations if item.target_stage_key == stage_key}
    for check in checks:
        item = by_id.get(check.obligation_id)
        if item is None:
            logger.warning(
                "Obligation check ignored: %s does not target stage %s",
                check.obligation_id,
                stage_key,
            )
            continue
        item.status = check.status
        item.locator = check.locator if check.status == "controlled" else None
        item.note = check.note if check.status == "unresolved" else None
        item.checked_by = str(consultation_id)
    store(run, obligations)


def _next_number(obligations: list[Obligation]) -> int:
    numbers = [
        int(item.obligation_id[1:])
        for item in obligations
        if item.obligation_id[1:].isdigit() and item.obligation_id[0] == "R"
    ]
    return max(numbers, default=0) + 1


async def carry_forward(db, app_state, run, stage_run, selection, next_config) -> None:
    """On accept: move uncontrolled obligations on, and add one per risk the stage is accepted over.

    The risks are the open blocking findings of the latest review (anchored to a selected item, or
    to the whole artifact). The last stage targets `close`.

    Finding and point ids restart in every stage run, so an obligation that an earlier run of this
    stage left (the run was sent back here) is dropped: it describes an artifact that is replaced.
    """
    obligations = [item for item in load(run) if item.source_stage_key != stage_run.stage_key]
    target = next_config.stage_key if next_config is not None else CLOSE_TARGET
    for item in obligations:
        if item.target_stage_key == stage_run.stage_key and item.status != "controlled":
            item.target_stage_key = target
            item.status = "unresolved" if item.status == "unresolved" else "open"
    offered = stage_run.config_snapshot.get("selection")
    chosen = set(selection.get(offered["key"]) or []) if offered else set()
    try:
        review = await latest_review(db, app_state, stage_run)
    except ReviewUnreadable:
        logger.warning("Obligations skipped: review of stage run %s is unreadable", stage_run.id)
        review = None
    known = {
        (item.source_stage_key, item.item_id, item.finding_id)
        for item in obligations
        if item.status != "controlled"
    }
    number = _next_number(obligations)

    def add(item_id, finding_id, text):
        nonlocal number
        key = (stage_run.stage_key, item_id, finding_id)
        if key in known:
            return
        known.add(key)
        obligations.append(
            Obligation(
                obligation_id=f"R{number}",
                source_stage_key=stage_run.stage_key,
                item_id=item_id,
                finding_id=finding_id,
                text=text,
                target_stage_key=target,
            )
        )
        number += 1

    for finding in review.findings if review else []:
        item_id = hypothesis_id(finding.anchor.locator)
        carried = finding.severity == "blocking" or (
            finding.severity == "major" and finding.kind != FindingKind.fix
        )
        if carried and (item_id is None or item_id in chosen):
            add(item_id, finding.finding_id, finding.issue)
    store(run, obligations)


def guidance_line(item: Obligation) -> str:
    origin = ", ".join(
        part
        for part in (
            item.source_stage_key,
            item.item_id,
            f"finding {item.finding_id}" if item.finding_id else None,
        )
        if part
    )
    text = " ".join(item.text.split())
    excerpt = text if len(text) <= POINTER_EXCERPT else f"{text[:POINTER_EXCERPT].rstrip()}..."
    return (
        f"Known risk {item.obligation_id} (from {origin}): {excerpt} "
        f"Full text: open request {item.obligation_id}. State in your output how it is controlled."
    )


def open_request(item: Obligation) -> OpenRequestInput:
    """The obligation as the typed record the next stage reads: its text whole."""
    return OpenRequestInput(
        request_id=item.obligation_id,
        source_stage_key=item.source_stage_key,
        target_stage_key=item.target_stage_key,
        finding_id=item.finding_id,
        text=item.text,
        status="unresolved" if item.status == "unresolved" else "open",
    )
