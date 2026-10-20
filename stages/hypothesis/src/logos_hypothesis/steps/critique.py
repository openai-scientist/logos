"""Critique & Refine: an independent review of the set, and a revision when it finds flaws.

Pass 1 reviews the set ``hypothesize`` wrote. When the review has blocking findings and the
revision budget (``review_policy.max_auto_revisions``) allows it, the step returns to itself:
the next pass writes the set again from those findings and reviews the new set. A researcher
comment at the final gate sends the run back here too, with the researcher's findings. When the
budget is used up the run goes on with the best set it has and ``review_complete=false`` (R1).
"""

from __future__ import annotations

from difflib import unified_diff
from typing import Any

from logos_engine import RunContext, StepError, StepResult

from logos_hypothesis import documents, names
from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import claim_support, hypothesis_gen
from logos_hypothesis.science.hypothesis_gen import render_hypotheses_markdown
from logos_hypothesis.science.synthesis import load_cards
from logos_hypothesis.steps import CRITIQUE, VERIFY, upstream
from logos_hypothesis.workspace import Workspace, gate_feedback

#: {"auto_revisions": passes the review caused, "revise": bool, "draft_id": the set last uploaded}
STATE = "critique_state.json"


def blocking_findings(review: dict[str, Any]) -> list[dict[str, Any]]:
    """The review's blocking findings as feedback lines. Ids follow the review's own numbering
    (``F<round>-<n>``), which the next review asks to see answered."""
    round_ = review.get("round")
    return [
        {
            "finding_id": f"F{round_}-{n}",
            "locator": f"item:{f['hypothesis_id']}/{f['field']}",
            "issue": f["issue"],
            "suggestion": f.get("suggestion"),
        }
        for n, f in enumerate(review.get("findings") or [], 1)
        if f.get("severity") == "blocking"
    ]


#: Failures a kept set cannot cover: the run itself is misconfigured.
_FATAL = frozenset({"LLM_CONFIG", "CREDENTIALS_REQUIRED", "MISSING_INPUT"})


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    state = ctx.read_json(CRITIQUE, STATE) if ctx.exists(CRITIQUE, STATE) else {}
    researcher = gate_feedback(ctx, VERIFY)
    with Workspace(ctx, kit, CRITIQUE, upstream(CRITIQUE), revises=True) as ws:
        previous = ws.art.read_archived_json(ctx.attempt - 1, 8, "review.json")
        by_review = bool(state.get("revise")) and isinstance(previous, dict)
        findings: list[dict[str, Any]] | None = None
        before: dict[str, Any] | None = None
        note = ""
        failed_revision = ""
        if researcher:
            findings, note = researcher["findings"], researcher.get("note", "")
        elif by_review:
            findings = blocking_findings(previous)
        if findings is not None:
            before = ws.art.read_archived_json(ctx.attempt - 1, 8, "hypotheses.json")
            feedback = hypothesis_gen.revision_feedback(findings, before["hypotheses"], note)
            try:
                await ws.run_stage(Step.HYPOTHESIS_GEN, hypothesis_gen.generate, feedback=feedback)
            except StepError as exc:
                # R1 (live run 8): a revision the model cannot make valid keeps the reviewed set.
                if exc.code in _FATAL or not ws.art.restore_archived_stage(ctx.attempt - 1, 8):
                    raise
                failed_revision = str(exc)

        review = await ws.call(ws.stage_context(Step.HYPOTHESIS_GEN), hypothesis_gen.review)
        support_gaps: list[str] = []
        support: dict[str, Any] = {"pairs": []}
        if ctx.settings.claim_support_check and not review.get("error"):
            sctx = ws.stage_context(Step.HYPOTHESIS_GEN)
            support = await claim_support.check(
                ctx, ws.art.read_json(8, "hypotheses.json")["hypotheses"], load_cards(sctx)
            )
            ws.art.write_json(8, claim_support.FILE, support)
            support_gaps = claim_support.apply(review, support)
            ws.art.write_json(8, "review.json", review)
        _label_support(ws, support)
        draft_id = await _publish_review(ctx, ws, review, before, state.get("draft_id"))
        for finding in review["findings"]:
            ctx.emit(
                names.REVIEW_FINDING,
                {"round": review["round"], **finding},
                summary=(
                    f"{str(finding['severity']).capitalize()} · {finding['category']}: "
                    f"{finding['issue']}"
                )[:240],
            )
        blocking = [f for f in review["findings"] if f["severity"] == "blocking"]
        auto_used = int(state.get("auto_revisions", 0)) + (1 if by_review and not researcher else 0)
        error = review.get("error")
        revise = (
            not review["passed"]
            and not error
            and not failed_revision
            and auto_used < ctx.limits.max_auto_revisions
        )
        gaps = [*support_gaps]
        if failed_revision:
            gaps.append(f"the revision could not produce a valid set: {failed_revision}")
        if error:
            gaps.append(f"the independent review could not be completed: {error}")
        elif not review["passed"] and not revise:
            gaps.append(
                f"{len(blocking)} blocking finding(s) of the independent review are still open"
            )
        return ws.finish(
            {STATE: {"auto_revisions": auto_used, "revise": revise, "draft_id": draft_id}},
            next=CRITIQUE if revise else None,
            review_complete=bool(review["passed"]) and not error,
            gaps=gaps,
        )


def _label_support(ws: Workspace, support: dict[str, Any]) -> None:
    """Record each hypothesis' evidence-support label in the set (json and Markdown)."""
    doc = ws.art.read_json(8, "hypotheses.json")
    labels = claim_support.support_labels(support, doc["hypotheses"])
    for h in doc["hypotheses"]:
        h["evidence_support"] = labels[str(h["id"])]
    ws.art.write_json(8, "hypotheses.json", doc)
    ws.art.write_text(8, "hypotheses.md", render_hypotheses_markdown(doc))


async def _publish_review(
    ctx: RunContext,
    ws: Workspace,
    review: dict[str, Any],
    before: dict[str, Any] | None,
    before_id: str | None,
) -> str:
    """Publish the set under review, the revision that led to it (when there was one) and the
    findings that name it. Returns the id of the uploaded set."""
    art = ws.art
    draft = (
        names.HYPOTHESES_FILE,
        names.HYPOTHESES,
        documents.hypotheses_document(
            art.read_json(8, "hypotheses.json"),
            None,
            load_cards(ws.stage_context(Step.HYPOTHESIS_GEN)),
        ),
    )
    draft_id = await ctx.upload(*draft)
    if before is not None and before_id and art.exists(8, "revision_responses.json"):
        await ctx.publish_revision(
            int(review["round"]) - 1,
            before_id,
            draft_id,
            "".join(
                unified_diff(
                    render_hypotheses_markdown(before).splitlines(keepends=True),
                    art.read_text(8, "hypotheses.md").splitlines(keepends=True),
                    fromfile="before/hypotheses.md",
                    tofile="after/hypotheses.md",
                )
            ),
            documents.revision_response(art.read_json(8, "revision_responses.json")),
        )
    await ctx.publish_review(
        int(review["round"]),
        draft,
        documents.review_findings(review),
        bool(review["passed"]),
        review.get("error"),
    )
    return draft_id
