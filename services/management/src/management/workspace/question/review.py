"""The independent review of a question Workspace as the platform's review tools read and answer
it (``final_review``, ``kinds.ReviewOf``); the review itself is ``critic``."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_agent import Refused
from logos_data.review import ENDED as REVIEWED
from logos_question import phases, review

from management.workspace import context as context_engine
from management.workspace.final_review import ASKED, background_of
from management.workspace.models import Workspace
from management.workspace.question import critic, store
from management.workspace.record import Actor, study_writes


async def report(db, workspace: Workspace) -> dict[str, Any] | None:
    """The latest review: its id, state and findings, each with its answer; None before any."""
    record = await store.load(db, workspace)
    found = phases.critique_of(record)
    answers = phases.resolutions(record, found) if found else {}
    asked = {p.index for p in phases.review_points(record, found) if p.asks} if found else set()
    return (
        None
        if found is None
        else {
            "review_id": found.id,
            "version": 1,
            "state": phases.critique_state(record),
            "agreement": None
            if found.agreement is None
            else found.agreement.model_dump(mode="json"),
            "findings": [
                {
                    **item.model_dump(),
                    "asks": index in asked,
                    "answer": answers[index].model_dump() if index in answers else None,
                }
                for index, item in enumerate(found.objections)
            ],
            "how_to_read": ASKED,
            # what only another round can read: no version of it was reviewed
            "new_since_review": phases.beyond_review(record),
        }
    )


async def current(db, workspace: Workspace) -> bool:
    """Whether the review already reads this version: another round would read the same."""
    record = await store.load(db, workspace)
    return phases.critique_state(record) in REVIEWED and not phases.beyond_review(record)


async def perform(app_state, workspace: Workspace, user_id: UUID) -> dict[str, Any]:
    return await critic.critique(app_state, workspace, user_id)


def task(app_state, workspace_id: UUID):
    """The review code started that runs now, or None."""
    return background_of(app_state).tasks.get(workspace_id)


async def recheck(
    context,
    actor: Actor,
    workspace: Workspace,
    review_id: str,
    version: int,
    index: int,
    verdict: str,
    evidence: list[str],
    reason: str,
    needs: str,
) -> dict[str, Any]:
    """Record the recheck of one finding, on evidence the agent may read."""
    app_state, workspace_id = context.app_state, context.workspace_id
    # read before the write: the manifest reads the documents
    manifest = await context_engine.assemble(app_state, workspace_id)
    sources = {item.id for item in manifest.items}
    async with study_writes(app_state, workspace_id) as db:
        record = await store.load(db, workspace)
        found = phases.critique_of(record)
        if found is None or found.id != review_id or found.state != "done":
            raise Refused("Read the current completed review before recording a recheck")
        # what the agent may cite is what it may read: the record's items, the
        # papers its searches found and every source of its manifest
        citable = {item.id for item in record.items()} | set(review.found(record))
        citable |= sources
        unknown = sorted(set(evidence) - citable)
        if unknown or review_id in evidence:
            raise Refused(
                "Cite what you read other than the Critic report: an item of the "
                "record, a paper of the searches, or a source of context_index "
                f"(doc:..., record:..., a pinned input); not found: {unknown}"
            )
        subject = found.objections[index] if 0 <= index < len(found.objections) else None
        if (
            verdict == "fixed"
            and subject is not None
            and subject.subject in found.on
            and subject.by == "critic"
            and not set(evidence) & phases.made_since(record, found)
        ):
            raise Refused(
                "Nothing cited was made after the review, so nothing shows the "
                "repair: make it (question_run_code, question_propose_hypothesis "
                "with replaces, or question_request_correct when the question itself "
                "means something else) and cite what you made. A check or a rule the "
                "plan decides is confirmed, with needs naming the design"
            )
        phases.resolve(
            record,
            needs=needs,
            objection=index,
            outcome="disagree" if verdict == "dismissed" else verdict,
            why=reason,
            by=actor.label,
            evidence=evidence,
        )
        await store.flush(db, workspace, record, actor)
    return {}


def reviewed_once(record) -> bool:
    """A question's review is one round by default: one completed review stands."""
    found = phases.critique_of(record)
    return found is not None and found.state == "done"
