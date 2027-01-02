"""The writing engine: a research paper from an experiment result package, in twenty-five steps.

    Data    intake -> frame -> data_report -> evidence          (checkpoint F: the frame)
    Argue   axis -> debate -> toulmin -> graph -> evaluate        (gate: lock the claims)
    Write   journal (the join) -> outline -> contracts -> one step per section -> draft -> readback
    Verify  journal_fit -> review -> revision -> signoff           (gate: sign the manuscript)
    Export  export

The writing frame (how the paper will be written: the journal's rules, the moves of each section,
the style) is built from the journal profile alone, beside the argument. The data stages check the
package, lay it into the standard report frame, set the claim ceiling and index the evidence. The
argue stages label every statement, argue every claim, draw it in six parts, build the argument
graph and evaluate it; the researcher locks the claims. The write stages join the claims with the
frame (code checks that they fit), plan the paper down to each sentence, draft it
and read it back against the frozen graph. The verify stages align the style; an editor then screens
the draft and sends it back to the stage that made a fault, holds it for a person, or sends it to
three independent reviewers; the revision patches what they found and the draft is built; the
researcher signs. The
export stage runs the shared gates once more with the signature and writes the final package:
``ready`` only when every gate passed, nothing blocks and the researcher signed, else a draft that
lists its open items.

The researcher is also asked, inside a stage and only when it matters: whether to start from the
record, how strongly to word the findings, and whatever the record cannot settle (an analysis
outside the plan, an inconclusive result, a deadlocked claim, a widened claim, reviewers who
disagree). In auto mode the recommended answer is taken and recorded.

Read this file to know what the engine does; each stage is in ``steps/``.
"""

from __future__ import annotations

import datetime as dt
from functools import partial
from importlib import metadata
from pathlib import Path

from logos_contract import (
    PLATFORM_EXPERIMENT_RESULT,
    REVIEW_FINDINGS,
    REVISION_DIFF,
    REVISION_RESPONSE,
    GateAnswer,
    GateKind,
    InteractionMode,
    Phase,
)
from logos_contract.artifacts.hypothesis import HYPOTHESIS_EVIDENCE, HYPOTHESIS_HYPOTHESES
from logos_contract.artifacts.locked_plans import PLATFORM_LOCKED_PLANS
from logos_contract.artifacts.writing_bank import PLATFORM_WRITING_BANK_FRAME
from logos_engine import (
    REVIEW_FINDINGS_FILE,
    REVISION_DIFF_FILE,
    REVISION_RESPONSE_FILE,
    EngineSpec,
    GateSpec,
    RunContext,
    Step,
)

from logos_writing import checkpoints, decisions, gate_words, reopen, words_vi  # noqa: F401
from logos_writing import desk as editor
from logos_writing.feedback import Feedback
from logos_writing.in_english import IN_ENGLISH
from logos_writing.question_reading import QUESTION_TABLE
from logos_writing.settings import WritingSettings
from logos_writing.steps import (
    axis,
    bank_writing,
    contracts,
    data_report,
    debate,
    document,
    draft,
    evaluate,
    evidence,
    export,
    frame,
    graph,
    intake,
    journal_fit,
    journal_merge,
    outline,
    readback,
    review,
    revision,
    signoff,
    stage_review,
    toulmin,
)
from logos_writing.steps import common as c
from logos_writing.steps.bank_claims import BANK_CLAIMS_FILE
from logos_writing.steps.intake import FetchFactory, live_fetch
from logos_writing.steps.whole import WHOLE_READ_JSON
from logos_writing.synthesis import SYNTHESIS_PLAN
from logos_writing.technique_reading import TECHNIQUE_TABLE

ENGINE_KEY = "writing"
#: Where the editor may send a draft back: the claims, the plan, a section, the front matter.
DESK_BACK = ("evaluate", "contracts", *(draft.step_of(s) for s in draft.SECTION_ORDER), "draft")
DESK_PASSES = WritingSettings.model_fields["desk_returns"].metadata[-1].le
LIGHT = frozenset({InteractionMode.light})
LOCK, SIGN = "lock_claims", "sign_manuscript"
#: The step a run set to stop early ends after, and the output it publishes.
EARLY_END = {"contracts": ("contracts", c.MANUSCRIPT_TREE), "draft": ("draft", c.PAPER)}

OUTPUTS = {
    checkpoints.GATE_STATE: "gate_state",
    **{f"Scorecard_{k}.json": "scorecard" for k in checkpoints.FILE_KEYS},
    **{f"Options_{k}.json": "options" for k in checkpoints.FILE_KEYS},
    c.INTAKE_CHECKS: "intake_checks",
    IN_ENGLISH: "record_in_english",
    c.INTAKE_ISSUES: "intake_issues",
    c.DATA_REPORT: "data_report",
    c.CLAIM_CEILING: "claim_ceiling",
    c.LINK_CHAIN: "link_chain",
    c.EVIDENCE_LEDGER: "evidence_ledger",
    c.EXHIBITS: "exhibits",
    c.READINESS: "readiness_report",
    c.STATEMENTS: "statement_registry",
    c.LIFECYCLE: "lifecycle_links",
    c.DEBATE: "debate_record",
    c.DEBATE_DRAFT: "debate_record_draft",
    c.RULINGS: "rulings",
    c.TOULMIN: "toulmin_cards",
    **{name: "stage_review" for _, name in stage_review.REVIEWS.values()},
    c.GRAPH: "argument_graph",
    c.GRAPH_EVIDENCE: "graph_evidence_map",
    c.LABELS: "evaluation_labels",
    c.FROZEN: "frozen_graph",
    c.CLAIMS_VIEW: "claims_to_lock",
    c.ARGUMENT_PLAN: "argument_plan",
    BANK_CLAIMS_FILE: "bank_claims",
    bank_writing.TRACE_FILE: "bank_trace",
    bank_writing.CHECKS_FILE: "bank_checks",
    c.WRITING_FRAME: "frame",
    c.JOIN_REPORT: "join",
    c.JOURNAL_CONTRACT: "journal_contract",
    c.PLACEMENT_MAP: "placement_map",
    c.BLUEPRINT: "blueprint",
    c.SECTION_CONTRACTS: "section_contracts",
    c.STORY_PLAN: "story_plan",
    c.STORY_PLAN_DRAFT: "story_plan_draft",
    c.MANUSCRIPT_TREE: "manuscript_tree",
    c.MANUSCRIPT_TREE_DRAFT: "manuscript_tree_draft",
    SYNTHESIS_PLAN: "synthesis_plan",
    contracts.OUTLINE_READ_JSON: "outline_read",
    contracts.STEP_PLAN: "step_plan",
    axis.THREAT_TABLE: "threat_table",
    QUESTION_TABLE: "question_table",
    TECHNIQUE_TABLE: "technique_table",
    WHOLE_READ_JSON: "whole_read",
    draft.SECTION_JSON: "section",
    draft.SECTION_DRAFT: "section_draft",
    draft.FRONT_DRAFT: "front_draft",
    c.PAPER_JSON: "paper_json",
    c.DRAFT_1: "draft",
    c.PROVENANCE: "sentence_provenance",
    c.GRAPH_DELTA: "graph_delta",
    c.VERIFIED_DRAFT: "draft",
    c.FIT_REPORT: "journal_fit",
    c.ADAPTED_DRAFT: "draft",
    editor.LETTER_JSON: "desk_letter",
    editor.LETTER_MD: "desk_letter_view",
    c.REVIEWER_REPORTS: "reviewer_reports",
    review.SCORECARD: "review_scorecard",
    revision.RESPONSE_LETTER: "response_letter",
    c.ISSUES: "issue_backlog",
    c.DRAFT_2: "draft",
    c.CHANGE_LOG: "change_log",
    c.PACKAGE_ZIP: "submission_package",
    c.APPROVALS: "approval_ledger",
    c.DISCLOSURE: "disclosure",
    c.PAPER: "paper",
    c.PDF: "pdf",
    c.VERIFICATION: "verification",
    c.OPEN_ISSUES: "open_issues",
    c.SHEET: "verification_sheet",
    c.VERIFIER: "verifier_report",
}

ACTIVITY_TYPES = [
    f"{ENGINE_KEY}.{name}"
    for name in (
        "package_read",
        "frame_ready",
        "stage_review",
        "objections_open",
        "warrants_open",
        "data_report_ready",
        "ledger_ready",
        "statements_labelled",
        "debate_closed",
        "cards_drawn",
        "graph_built",
        "claims_evaluated",
        "contract_merged",
        "story_planned",
        "outline_ready",
        "contracts_ready",
        "outline_published",
        "draft_published",
        "checkpoint_opened",
        "gate_evaluated",
        "gate_reopened",
        "policy_approved",
        "step_progress",
        "section_brief",
        "section_written",
        "section_skipped",
        "section_checked",
        "readback_done",
        "journal_fit",
        "desk_decided",
        "reviewed",
        "revised",
        "revision_change",
        "signoff_ready",
        "exported",
        "assumption",
        "step_retry",
        "usage.assumed",
        "agent.usage_assumed",
        "ask_user",
        "ask_user_answered",
        "provider_unavailable",
        "run_reused",
        "run_not_reused",
        "run_revising",
    )
]


def _version() -> str:
    try:
        return metadata.version("logos-writing")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _comments(answer: GateAnswer) -> list[dict]:
    """The researcher's comment: the text, then each finding as given."""
    out = []
    if answer.text and answer.text.strip():
        out.append({"locator": "paper", "issue": answer.text.strip(), "suggestion": None})
    out += [
        {"locator": f.anchor.locator, "issue": f.issue, "suggestion": f.suggestion}
        for f in answer.findings
    ]
    return out


#: The feedback key of the findings the researcher gave at the claims lock when no send-back was
#: left: kept, and shown at the lock and at the sign-off.
OPEN_AT_LOCK = "lock_open_findings"


def _open_lines(found: list[dict]) -> str:
    """The researcher's findings that no send-back was left for, as lines under their heading."""
    if not found:
        return ""
    lines = [f"{f['locator']}: {f['issue']}" for f in found]
    return f"\n{gate_words.OPEN_AT_LOCK}\n- " + "\n- ".join(lines)


def _who(answer: GateAnswer) -> str:
    return answer.decided_by or answer.actor


def build_spec(runs_root: Path, *, fetch_factory: FetchFactory = live_fetch) -> EngineSpec:
    """``runs_root`` is the engine's runs root: gate answers are kept beside each run.
    ``fetch_factory`` builds the HTTP lookup of references (tests pass a fake one)."""
    feedback = Feedback(runs_root)
    reopen.FEEDBACK = feedback

    def record(ctx: RunContext, gate: str, answer: GateAnswer) -> None:
        feedback.save(
            ctx,
            "approvals",
            (feedback.load(ctx, "approvals") or [])
            + [
                {
                    "gate": gate,
                    "action": answer.action,
                    "by": _who(answer),
                    "actor": answer.actor,
                    "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                }
            ],
        )

    def lock_payload(ctx: RunContext):
        lacks = [
            (r.need, r.reason or "")
            for r in c.package_of(ctx).quality.readiness
            if r.status == "missing"
        ]
        prompt = gate_words.lock_prompt(ctx.read_json("evaluate", c.LABELS), lacks)
        if not ctx.passes_left("axis"):
            # a comment can no longer send the claims back: say so before the researcher writes
            prompt = prompt.replace(gate_words.LOCK_REFUSE, gate_words.LOCK_NO_SEND_BACK)
        prompt += _open_lines(feedback.load(ctx, OPEN_AT_LOCK) or [])
        from logos_writing.steps.export import research_decisions

        prompt += gate_words.reopen_lines(research_decisions(ctx))
        return prompt, [c.CLAIMS_VIEW, c.ARGUMENT_PLAN, c.LABELS]

    def reopened(ctx: RunContext, answer: GateAnswer) -> str | None:
        """The step to go back to for the decisions the answer opens again, when an edge to it
        has a pass left; the refused ones are kept with why."""
        from logos_writing.steps.export import research_decisions

        given = reopen.asked(answer.params)
        if not given:
            return None
        standing = reopen.record(ctx, feedback, given, research_decisions(ctx), _who(answer))
        target = reopen.earliest(standing, [s.key for s in spec.steps])
        return target if target is not None and ctx.passes_left(target) else None

    def lock_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
        record(ctx, "G1", answer)
        back = reopened(ctx, answer)
        if back is not None:
            return back
        # Decisions on parts of the argument plan: the plan is built again with them and shown
        # before it is locked.
        decided = answer.params.get("plan") if answer.action == "approve" else None
        if decided and ctx.passes_left("evaluate"):
            rounds = feedback.load(ctx, evaluate.PLAN_GATE) or []
            feedback.save(
                ctx, evaluate.PLAN_GATE, rounds + [{"by": _who(answer), "decisions": decided}]
            )
            return "evaluate"
        # A gap a source the paper read already answers breaks a rule of every paper, so it goes
        # back to be worded again whatever the answer, while a send-back is left.
        answered = [
            {
                "locator": a["statement_id"],
                "issue": f"{a['source']} already reports what this gap says is not known: "
                f"“{a['sentence']}”",
                "suggestion": "Word the gap from what the reviewed studies leave open.",
            }
            for a in (ctx.read_json("evaluate", c.LABELS).get("answered_gaps") or [])
        ]
        if answered and ctx.passes_left("axis"):
            comments = _comments(answer) if answer.action == "comment" else []
            feedback.save(
                ctx, axis.GATE, (feedback.load(ctx, axis.GATE) or []) + comments + answered
            )
            return "axis"
        if answered:
            # No send-back is left: the answered gaps stay open findings, shown at sign-off.
            kept = feedback.load(ctx, OPEN_AT_LOCK) or []
            feedback.save(ctx, OPEN_AT_LOCK, kept + [a for a in answered if a not in kept])
        if answer.action == "approve" and ctx.passes_left("debate") and debate.unargued(ctx):
            # A claim reworded at the lock is argued again in its new words before it is locked:
            # its objections and replies answered the old ones (I16 run 5: the replies to C1's
            # old wording, "C1 proposes the shift ... not an identified mechanism", became the
            # hedges of three sections after C1 was reworded to say how weighting moved the model)
            return "debate"
        if answer.action == "approve":
            locked = checkpoints.answered(
                ctx, feedback, "P1", "researcher", keep_failing=not ctx.passes_left("axis")
            )
            fails = ctx.read_json("evaluate", c.LABELS).get("plan_fails") or []
            if not locked and fails and ctx.passes_left("axis"):
                # A plan that breaks a hard rule is never written from: it goes back to the
                # statements with what fails, now, rather than stopping the draft hours later.
                feedback.save(
                    ctx,
                    axis.GATE,
                    (feedback.load(ctx, axis.GATE) or [])
                    + [{"locator": "argument plan", "issue": f, "suggestion": None} for f in fails],
                )
                return "axis"
        if answer.action != "comment":
            return None
        if not ctx.passes_left("axis"):
            # No send-back is left: the comment is kept as the researcher's open finding, never
            # dropped, and the lock is asked again with it, since only the researcher locks the
            # claims. With no pass left to ask again, the draft stops on the unapproved lock.
            kept = feedback.load(ctx, OPEN_AT_LOCK) or []
            feedback.save(ctx, OPEN_AT_LOCK, kept + _comments(answer))
            return "evaluate" if ctx.passes_left("evaluate") else None
        feedback.save(ctx, axis.GATE, (feedback.load(ctx, axis.GATE) or []) + _comments(answer))
        return "axis"

    def sign_payload(ctx: RunContext):
        report = ctx.read_json("signoff", c.VERIFICATION)
        todo = [r["message"] for r in report["reasons"] if r["gate"] != "signature"]
        prompt = gate_words.SIGN_ASK
        if todo:
            prompt += f"\n{gate_words.STILL_OPEN}\n- " + "\n- ".join(todo)
        if undone := signoff.put_back(ctx):
            prompt += f"\n{gate_words.PUT_BACK}\n- " + "\n- ".join(undone)
        prompt += _open_lines(feedback.load(ctx, OPEN_AT_LOCK) or [])
        from logos_writing.steps.export import research_decisions

        prompt += gate_words.reopen_lines(research_decisions(ctx))
        by_policy = checkpoints.policy_lines(checkpoints.load_state(ctx, feedback))
        if by_policy:
            prompt += f"\n{gate_words.BY_POLICY}\n- "
            prompt += "\n- ".join(by_policy)
        if ctx.exists("review", c.ISSUES):
            backlog = ctx.read_json("review", c.ISSUES)["issues"]
            open_ = decisions.undecided(
                decisions.apply(backlog, decisions.entries(feedback, ctx)), []
            )
            if open_:
                prompt += f"\n{gate_words.DECIDE_ISSUES}"
                for kind, choices in decisions.CHOICES.items():
                    mine = [i for i in open_ if i.get("decision_class", "other") == kind]
                    if mine:
                        prompt += f"\n{kind} ({' / '.join(choices)}):\n- " + "\n- ".join(
                            f"{i['comment_id']} at {i['locator']}: {i['issue']}" for i in mine
                        )
        concerns = editor.open_items(feedback.load(ctx, editor.STATE))["concerns"]
        if concerns:
            prompt += f"\n{gate_words.EDITOR}\n- "
            prompt += "\n- ".join(concerns)
        names = [c.PAPER, c.VERIFICATION, c.OPEN_ISSUES, c.DISCLOSURE]
        return prompt, names + ([c.PDF] if ctx.exists("signoff", c.PDF) else [])

    def sign_apply(ctx: RunContext, answer: GateAnswer) -> str | None:
        record(ctx, "G3", answer)
        back = reopened(ctx, answer)
        if back is not None:
            return back
        given = answer.params.get("issues")
        accepted, contests = [], []
        if isinstance(given, dict) and given and ctx.exists("review", c.ISSUES):
            backlog = ctx.read_json("review", c.ISSUES)["issues"]
            by_id = {i["comment_id"]: i for i in backlog}
            for e in decisions.record(feedback, ctx, given, backlog, _who(answer)):
                if not e["valid"]:
                    continue
                if e["decision"] == "accept":
                    accepted.append({**by_id[e["issue_id"]], "route": "revision"})
                elif e["decision"] in ("contest", "override") and (
                    e["decision_class"] == "scientific"
                ):
                    contests.append(e["issue_id"])
        # A sentence the checker refused, kept for the researcher to rule on, stands on the
        # researcher's ruling: the words of the sentence as printed and why they stand. It is
        # recorded as ruled, never as passed, and the paper is checked again with it.
        ruled = [
            {
                "sentence": str(x["sentence"]).strip(),
                "why": str(x["why"]).strip(),
                "by": _who(answer),
            }
            for x in answer.params.get("rulings") or []
            if isinstance(x, dict)
            and str(x.get("sentence", "")).strip()
            and str(x.get("why", "")).strip()
        ]
        if ruled:
            from logos_writing.steps.revision import RULINGS

            feedback.save(ctx, RULINGS, (feedback.load(ctx, RULINGS) or []) + ruled)
        if answer.action != "comment" and not accepted and not contests and not ruled:
            return None
        if not ctx.passes_left("revision"):
            return None
        issues = accepted + [
            {
                "comment_id": f"researcher-{n}",
                "reviewer": "researcher",
                "locator": x["locator"],
                "severity": "blocking",
                "category": "other",
                "issue": x["issue"],
                "suggestion": x["suggestion"] or "",
                "needs_analysis": "",
                "route": "revision",
                "settled": False,
            }
            for n, x in enumerate(_comments(answer) if answer.action == "comment" else [], start=1)
        ]
        feedback.save(ctx, "signoff", {"issues": issues, "contests": contests, "consumed": False})
        return "revision"

    def step(key: str, label: str, phase: Phase, fn, **kw) -> Step:
        return Step(key, label, phase, fn, **kw)

    spec = EngineSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        settings_model=WritingSettings,
        # A step sent back to reruns with the step that sent back; a step between them reruns
        # only when a product it read changed, by the hashes its manifest recorded.
        steps=[
            step(
                "intake",
                "Run Output Intake",
                Phase.drafting,
                partial(intake.run, fetch_factory=fetch_factory),
                retryable=True,
            ),
            # Guided runs only: a review at the end of each group of stages.
            step(
                "review_intake",
                "Review: What the Experiment Handed Over",
                Phase.drafting,
                partial(stage_review.run, key="review_intake"),
            ),
            # The writing frame, built beside the argument: it reads the journal profile alone.
            step(
                "frame",
                "Writing Frame",
                Phase.drafting,
                partial(frame.run, feedback=feedback),
            ),
            step("data_report", "Standard Data Report", Phase.drafting, data_report.run),
            step("evidence", "Evidence Ledger & Research Readiness", Phase.drafting, evidence.run),
            step(
                "review_record",
                "Review: The Study and Its Evidence",
                Phase.drafting,
                partial(stage_review.run, key="review_record"),
            ),
            step(
                "axis",
                "Scientific Axis-4 Labelling",
                Phase.drafting,
                partial(axis.run, feedback=feedback),
            ),
            step(
                "review_statements",
                "Review: Every Statement Labelled",
                Phase.drafting,
                partial(stage_review.run, key="review_statements"),
            ),
            step("debate", "Multi-Agent Argumentation", Phase.drafting, debate.run),
            step("toulmin", "Toulmin Decomposition", Phase.drafting, toulmin.run),
            step(
                "review_argument",
                "Review: The Claims Argued and Drawn",
                Phase.drafting,
                partial(stage_review.run, key="review_argument"),
            ),
            step("graph", "AIF Argument Graph Construction", Phase.drafting, graph.run),
            step(
                "evaluate",
                "Argument Evaluation (ASPIC+) & Validation",
                Phase.drafting,
                partial(evaluate.run, feedback=feedback),
            ),
            step(
                "journal",
                "Join: Writing Frame and Argument",
                Phase.drafting,
                partial(journal_merge.run, feedback=feedback),
            ),
            step(
                "outline",
                "IMRaD Outline & Section Blueprint",
                Phase.drafting,
                partial(outline.run, feedback=feedback),
            ),
            step(
                "contracts",
                "Paragraph & Sentence Contracts",
                Phase.drafting,
                partial(contracts.run, feedback=feedback),
            ),
            *[
                step(
                    draft.step_of(sid),
                    f"Section Drafting: {sid.capitalize()}",
                    Phase.drafting,
                    partial(draft.section_run, feedback=feedback, section_id=sid),
                )
                for sid in draft.SECTION_ORDER
            ],
            step(
                "draft",
                "Front Matter & Draft Assembly",
                Phase.drafting,
                partial(draft.run, feedback=feedback),
            ),
            step("readback", "Reverse AIF Verification", Phase.reviewing, readback.run),
            step(
                "journal_fit", "Journal Fit & Language Alignment", Phase.reviewing, journal_fit.run
            ),
            step(
                "review",
                "Multi-Agent Peer Review",
                Phase.reviewing,
                partial(review.run, feedback=feedback),
            ),
            step(
                "revision",
                "Issue-Guided Revision & Reverification",
                Phase.revising,
                partial(revision.run, feedback=feedback),
            ),
            step(
                "signoff",
                "Final Approval & Export",
                Phase.reviewing,
                partial(signoff.run, feedback=feedback),
            ),
            step(
                "export",
                "Readiness & Export",
                Phase.reviewing,
                partial(export.run, feedback=feedback),
            ),
        ],
        edges={
            "evaluate": ["data_report", "axis", "debate", "evaluate"],
            # The editor sends the draft back to where its fault was made, or past the reviewers
            # to sign-off when it holds the paper.
            "review": [*DESK_BACK, "signoff"],
            "revision": ["review"],
            # The researcher may open a decision again at sign-off: back to the step taking it.
            "signoff": [
                "revision",
                "data_report",
                "axis",
                "evaluate",
                "contracts",
                "draft_conclusion",
            ],
        },
        max_loops={
            ("evaluate", "axis"): 2,
            ("evaluate", "evaluate"): 3,
            # a claim reworded at the lock is argued again once
            ("evaluate", "debate"): 1,
            # As many passes as the editor may send back, so a second send back to the same
            # stage is never cut short (an exhausted edge would skip the reviewers unseen).
            **{("review", target): DESK_PASSES for target in DESK_BACK},
            ("revision", "review"): 2,
            # The researcher reads the paper again after each: a person closes this loop.
            ("signoff", "revision"): 3,
            ("evaluate", "data_report"): 1,
            **{("signoff", s): 1 for s in ("data_report", "axis", "evaluate", "contracts")},
            ("signoff", "draft_conclusion"): 1,
        },
        gates=[
            GateSpec(
                key=LOCK,
                kind=GateKind.artifact_review,
                after_step="evaluate",
                modes=LIGHT,
                payload=lock_payload,
                apply=lock_apply,
                action="lock_claims",
            ),
            GateSpec(
                key=SIGN,
                kind=GateKind.artifact_review,
                after_step="signoff",
                modes=LIGHT,
                payload=sign_payload,
                apply=sign_apply,
                action="signoff",
            ),
        ],
        primary_artifact=c.PAPER,
        output_schemas={
            **{name: f"{ENGINE_KEY}.{schema}/v1" for name, schema in OUTPUTS.items()},
            review.REVIEWED: f"{ENGINE_KEY}.paper/v1",
            revision.BEFORE: f"{ENGINE_KEY}.paper/v1",
            revision.AFTER: f"{ENGINE_KEY}.paper/v1",
            REVIEW_FINDINGS_FILE: REVIEW_FINDINGS,
            REVISION_DIFF_FILE: REVISION_DIFF,
            REVISION_RESPONSE_FILE: REVISION_RESPONSE,
        },
        # The hypothesis stage's artifacts are optional: without them the paper is written from
        # the experiment result alone, and the run says the cards are missing.
        input_schemas=[
            PLATFORM_EXPERIMENT_RESULT,
            HYPOTHESIS_HYPOTHESES,
            HYPOTHESIS_EVIDENCE,
            # The Writing Bank snapshot of the chosen journal and research context (logos spec
            # 11, WB-202); without it the paper follows the generic profile.
            PLATFORM_WRITING_BANK_FRAME,
            # The plan files the study or studies locked, for the submission package.
            PLATFORM_LOCKED_PLANS,
        ],
        required_input_schemas=[PLATFORM_EXPERIMENT_RESULT],
        activity_types=ACTIVITY_TYPES,
        # A run set to stop after the contracts publishes the manuscript tree; after the draft,
        # the draft as it stands, marked unchecked.
        early_end=lambda ctx: EARLY_END.get(ctx.settings.stop_after or ""),
        # The paper as the researcher edits it, checked again on each save.
        tools={"check_document": document.check_document, "print_view": document.print_view},
        auto_revision=True,
        # The researcher follows the paper being built: each output goes up when its step is done.
        deliver_each_step=True,
    )
    return spec
