"""Translate current scientific findings with persistent engine-assigned identities."""

import json
from collections.abc import Callable
from contextlib import suppress
from typing import Literal

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN, Anchor, FindingCategory, RevisionItem
from logos_contract import Finding as WireFinding
from logos_engine import RunContext

from logos_experiment_design.contracts import Finding, WorkflowError
from logos_experiment_design.persistence.store import RunStore


def to_contract_finding(
    f: Finding,
    *,
    open_after_final: bool,
    open: bool = True,
    author: Literal["reviewer", "researcher"],
    artifact_id: str | None,
    finding_id: str,
) -> WireFinding:
    return WireFinding(
        finding_id=finding_id,
        author=author,
        anchor=Anchor(
            artifact_id=artifact_id,
            locator=f"section:{f.anchor}" if f.anchor else "document:exp_plan.md",
        ),
        severity=("blocking" if open_after_final else "major")
        if f.severity == "MAJOR"
        else "minor",
        category=f.category if f.category in FindingCategory else "other",
        kind=f.kind,
        issue=f.issue + " Consequence: " + f.consequence,
        suggestion=f.suggestion,
        evidence_refs=f.evidence_refs,
        open=open,
    )


PLAN_DRAFT = "exp_plan_draft.md"

CRITIC_REVIEWS = ("methodologist_review.json", "skeptic_review.json")
REJOINDERS = ("methodologist_rejoinder.json", "skeptic_rejoinder.json")


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _closed_by(store: RunStore, rejoinder: str) -> Callable[[Finding], bool]:
    """Which of a critic's objections its rejoinder closed.

    The rejoinder lists only the objections it maintains (as findings, no per-objection status),
    so an objection is closed when the rejoinder exists and none of its findings has the same
    anchor. An objection without an anchor cannot be matched: it stays open while the rejoinder
    maintains anything.
    """
    if not (store.path / "stage-04" / rejoinder).is_file():
        return lambda _: False
    maintained = json.loads(store.read(4, rejoinder)).get("findings", [])
    anchors = {_norm(m.get("anchor", "")) for m in maintained}
    return lambda f: not maintained or (bool(f.anchor.strip()) and _norm(f.anchor) not in anchors)


def mapped_findings(
    store: RunStore,
    stage: int,
    name: str,
    *,
    round: int,
    open_after_final: bool | None = None,
    closed: Callable[[Finding], bool] = lambda _: False,
):
    result = []
    for record in store.bound_findings(stage, name, round):
        finding_id = record.pop("finding_id")
        finding = Finding.model_validate(record)
        result.append(
            to_contract_finding(
                finding,
                open_after_final=stage == 5 if open_after_final is None else open_after_final,
                open=not closed(finding),
                author="reviewer",
                artifact_id=None,
                finding_id=finding_id,
            )
        )
    return result


def review_outcome(store: RunStore, *, round: int) -> tuple[list[WireFinding], bool]:
    """The findings of the current final review and whether the plan passed it."""
    if not store.valid(5):
        if not store.valid(4) or store.tampered(5):
            raise WorkflowError("Current final review is absent or invalid")
        # Stopped after the critics: their findings are what stays open (live: a stop before
        # the final check reported no findings, so the ledger and the published plan lost five).
        stopped = []
        for name in CRITIC_REVIEWS:
            with suppress(FileNotFoundError):
                stopped += mapped_findings(store, 4, name, round=round, open_after_final=True)
        if not any(f.severity == "blocking" for f in stopped):
            # `passed: false` needs a blocking finding (the contract checks it); say why.
            stopped.append(
                WireFinding(
                    finding_id=f"F{round}-review-incomplete",
                    author="reviewer",
                    anchor=Anchor(locator="document:exp_plan.md"),
                    severity="blocking",
                    category="other",
                    kind="fix",
                    issue="review incomplete: the run stopped before the final check",
                )
            )
        return stopped, False
    final = mapped_findings(store, 5, "final_review.json", round=round)
    original = []
    for name, rejoinder in zip(CRITIC_REVIEWS, REJOINDERS, strict=True):
        with suppress(FileNotFoundError):
            original += mapped_findings(
                store, 4, name, round=round, closed=_closed_by(store, rejoinder)
            )
    # A rejoinder's maintained MAJOR fix, or an unfinished rejoinder, stops the run as well
    # (engine `_final_options`), so it stays open.
    held = []
    for name in REJOINDERS:
        with suppress(FileNotFoundError):
            held += [
                f
                for f in mapped_findings(store, 4, name, round=round, open_after_final=True)
                if f.severity == "blocking"
                and (f.kind == "fix" or f.issue.startswith("review incomplete:"))
            ]
    # The contract's `passed` means no blocking finding of any kind; an open needs_evidence
    # MAJOR blocks it too (the Platform rejected such a report as unreadable).
    passed = not any(f.severity == "blocking" for f in [*held, *final])
    return [*original, *held, *final], passed


def revision_response(store: RunStore) -> list[RevisionItem]:
    metadata = json.loads(store.read(4, "revised_plan.json"))
    return [RevisionItem.model_validate(r) for r in metadata.get("responses", [])]


def deliver_review(
    ctx: RunContext, store: RunStore, plan: str, *, error: str | None = None
) -> None:
    """Publish the plan under review with its findings, or report why the review is invalid."""
    round = store.state.attempt
    if error is None:
        try:
            findings, passed = review_outcome(store, round=round)
        except WorkflowError as exc:
            error = f"The final review is invalid: {exc}"
        else:
            ctx.publish_review_blocking(
                round, (PLAN_DRAFT, EXPERIMENT_DESIGN_EXP_PLAN, plan), findings, passed
            )
            return
    ctx.review_completed(round, False, None, error)


def deliver_revision(ctx: RunContext, store: RunStore, data: dict) -> None:
    """Upload the plan before and after a revision, with its diff and the per-finding answers."""
    before = ctx.upload_blocking(PLAN_DRAFT, EXPERIMENT_DESIGN_EXP_PLAN, data["before"])
    after = ctx.upload_blocking(PLAN_DRAFT, EXPERIMENT_DESIGN_EXP_PLAN, data["after"])
    ctx.publish_revision_blocking(
        data["round"], before, after, data["patch"], revision_response(store)
    )
