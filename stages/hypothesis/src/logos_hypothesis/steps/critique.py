"""Critique & Refine: an independent review of the set, and a revision when it finds flaws.

Pass 1 reviews the set ``hypothesize`` wrote. When the review has blocking findings and the
revision budget (``review_policy.max_auto_revisions``) allows it, the step returns to itself:
the next pass writes the set again from those findings and reviews the new set. A researcher
comment at the final gate sends the run back here too, with the researcher's findings. When the
budget is used up the run goes on with the best set it has and ``review_complete=false``
(the run ends, incomplete).
"""

from __future__ import annotations

from difflib import unified_diff
from typing import Any

from logos_engine import PriorRun, Revision, RunContext, StepError, StepResult
from logos_engine.store import encode, write_atomic

from logos_hypothesis import documents, names
from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import claim_support, hypothesis_gen
from logos_hypothesis.science.hypothesis_gen import render_hypotheses_markdown
from logos_hypothesis.science.synthesis import load_cards
from logos_hypothesis.steps import CRITIQUE, LOCK, VERIFY, upstream
from logos_hypothesis.steps.lock import DECISION, apply_decision
from logos_hypothesis.storage.artifacts import stage_dirname
from logos_hypothesis.workspace import Workspace, feedback_findings, file_name, gate_feedback

#: {"auto_revisions": passes the review caused, "revise": bool, "draft_id": the set last uploaded,
#: "researcher_revision": the first pass of this run answered a researcher revision}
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


#: Said to the model when researcher findings come from a revision run: the validator accepts
#: ``not_fixed`` and ``rebutted`` only with a note, and every finding needs an answer.
_REVISION_ANSWERS = (
    'Answer a finding with "not_fixed" and a note that gives the reason when the change needs new '
    'literature or new data that this run does not have. Answer with "rebutted" and a note when '
    "you disagree with the finding. A finding may name a hypothesis id that the previous set "
    'does not have: answer it with "not_fixed" and a note that says the hypothesis no longer '
    "exists."
)


def _revision_findings(revision: Revision) -> dict[str, Any]:
    """The researcher's findings of a revision run, in the shape the in-run gate sends back."""
    return {
        "findings": feedback_findings(revision.findings),
        "note": "\n".join(revision.notes),
    }


def _accepted_before_id(ctx: RunContext, revision: Revision) -> str | None:
    """The Platform id of the accepted set: the newest hypotheses artifact of the stage's own
    history (the one the Platform accepted), else the one the findings are anchored to."""
    accepted = [r for r in ctx.request.inputs.history if r.schema_id == names.HYPOTHESES]
    if accepted:
        return accepted[-1].artifact_id
    for f in revision.findings:
        if f.anchor.artifact_id:
            return f.anchor.artifact_id
    return None


def _accepted_set(ws: Workspace, prior: PriorRun) -> tuple[dict[str, Any], str] | None:
    """The prior run's final set and its Markdown, or ``None`` when the prior run holds none.

    Lock writes the set only when the final gate changed it; otherwise the set is the critique's
    own, with the gate's decision (dropped, kept) applied here the way lock applies it.
    """
    sets, md = file_name(8, "hypotheses.json"), file_name(8, "hypotheses.md")
    if prior.exists(LOCK, sets):
        return prior.read_json(LOCK, sets), (
            prior.read_text(LOCK, md) if prior.exists(LOCK, md) else ""
        )
    if not prior.exists(CRITIQUE, sets):
        return None
    doc = prior.read_json(CRITIQUE, sets)
    decision = prior.read_json(VERIFY, DECISION) if prior.exists(VERIFY, DECISION) else {}
    final, problems = apply_decision(ws, doc, decision)
    if final is not doc:
        ws.warn(Step.HYPOTHESIS_GEN, problems)
        return final, render_hypotheses_markdown(final)
    return doc, prior.read_text(CRITIQUE, md) if prior.exists(CRITIQUE, md) else ""


def _seed_previous_set(ws: Workspace, revision: Revision) -> bool:
    """Make the set the researcher commented on the "previous attempt" of this first pass: the
    accepted set of the prior run when steps were reused, else the draft ``hypothesize`` wrote
    (every step ran again, so the prior set no longer matches the evidence). True when it is the
    accepted set."""
    accepted = _accepted_set(ws, revision.prior) if revision.reused and revision.prior else None
    if accepted is None:
        if revision.reused:
            ws.warn(
                Step.HYPOTHESIS_GEN,
                ["the prior run holds no final set: the findings apply to the fresh draft"],
            )
        doc = ws.art.read_json(8, "hypotheses.json")
        md = ws.art.read_text(8, "hypotheses.md") if ws.art.exists(8, "hypotheses.md") else ""
    else:
        doc, md = accepted
    target = ws.art.run_dir / "attempts" / str(ws.ctx.attempt - 1) / stage_dirname(8)
    write_atomic(target / "hypotheses.json", encode(doc))
    write_atomic(target / "hypotheses.md", (md or render_hypotheses_markdown(doc)).encode())
    return accepted is not None


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    first_pass = not ctx.exists(CRITIQUE, STATE)
    state = ctx.read_json(CRITIQUE, STATE) if not first_pass else {}
    revision = ctx.revision if first_pass else None
    if revision is not None and not (revision.findings or revision.notes):
        revision = None
    researcher = _revision_findings(revision) if revision else gate_feedback(ctx, VERIFY)
    with Workspace(ctx, kit, CRITIQUE, upstream(CRITIQUE), revises=True) as ws:
        before_id = state.get("draft_id")
        if revision is not None:
            if _seed_previous_set(ws, revision):
                before_id = _accepted_before_id(ctx, revision) or before_id
            else:
                # The findings apply to the fresh draft: that draft is the "before" document.
                before_id = await ctx.upload(*_draft(ws))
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
            if revision is not None and findings:
                feedback += "\n" + _REVISION_ANSWERS
            try:
                await ws.run_stage(Step.HYPOTHESIS_GEN, hypothesis_gen.generate, feedback=feedback)
            except StepError as exc:
                # A revision the model cannot make valid keeps the reviewed set.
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
        answered = revision is not None or bool(state.get("researcher_revision"))
        draft_id = await _publish_review(ctx, ws, review, before, before_id, answered)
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
            {
                STATE: {
                    "auto_revisions": auto_used,
                    "revise": revise,
                    "draft_id": draft_id,
                    "researcher_revision": answered,
                }
            },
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


def _draft(ws: Workspace) -> tuple[str, str, bytes]:
    """The set in the workspace as the document the Platform stores (name, schema, bytes)."""
    return (
        names.HYPOTHESES_FILE,
        names.HYPOTHESES,
        documents.hypotheses_document(
            ws.art.read_json(8, "hypotheses.json"),
            None,
            load_cards(ws.stage_context(Step.HYPOTHESIS_GEN)),
        ),
    )


async def _publish_review(
    ctx: RunContext,
    ws: Workspace,
    review: dict[str, Any],
    before: dict[str, Any] | None,
    before_id: str | None,
    researcher_revision: bool,
) -> str:
    """Publish the set under review, the revision that led to it (when there was one) and the
    findings that name it. Returns the id of the uploaded set. ``researcher_revision`` is true
    when this run answered a researcher revision before review round 1."""
    art = ws.art
    draft = _draft(ws)
    draft_id = await ctx.upload(*draft)
    if before is not None and before_id and art.exists(8, "revision_responses.json"):
        await ctx.publish_revision(
            # A revision run that answered the researcher did it before review round 1, so every
            # revision of that run is numbered one up: no two share a round.
            int(review["round"]) - (0 if researcher_revision else 1),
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
