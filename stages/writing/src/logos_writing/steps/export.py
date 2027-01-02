"""Readiness & Export, after the sign gate: the final package. The AI-use statement is written
again from the approval ledger, now with the researcher's answer at sign-off; the shared gates run
once more with that answer; and the paper is ``ready`` only when every gate passed, nothing blocks
and the researcher signed. A draft ships with its open items, listed beside the paper. The engine
never submits the manuscript."""

from __future__ import annotations

import hashlib
import json

from logos_engine import RunContext, StepResult

from logos_writing import lay
from logos_writing.checkpoints import STATE
from logos_writing.compile import compile_pdf
from logos_writing.decisions import entries as decision_entries
from logos_writing.decisions import latest
from logos_writing.desk import LETTER_JSON, LETTER_MD, LETTER_SCHEMA, letter_markdown
from logos_writing.desk import STATE as DESK
from logos_writing.desk import open_items as desk_open_items
from logos_writing.document import document_problems
from logos_writing.evidence import fits_models
from logos_writing.exhibits import tables
from logos_writing.feedback import Feedback
from logos_writing.free import reads
from logos_writing.gates import Signature
from logos_writing.package import formats, letters, reporting, supplement
from logos_writing.paper import Paper
from logos_writing.prompts import LAY
from logos_writing.readiness import open_issues
from logos_writing.render import (
    AUTHOR_BLOCK,
    blind_version,
    cited_keys,
    markdown,
    numbering,
    review_version,
)
from logos_writing.rubrics import _metadata_missing as metadata_missing
from logos_writing.steps.bank_writing import declarations_asked
from logos_writing.steps.common import (
    APPROVALS,
    DECISIONS,
    DISCLOSURE,
    FROZEN,
    ISSUES,
    OPEN_ISSUES,
    PACKAGE_ZIP,
    PAPER,
    PAPER_JSON,
    PDF,
    SHEET,
    VERIFICATION,
    VERIFIER,
    ask,
    bank_feedback_of,
    conflicts_of,
    decisions_of,
    frame_of,
    locked_plans_of,
    package_of,
    prior_keys,
    prior_rows,
    prior_summary,
    stage_event,
    statements_brief,
    threat_checklist,
    tree_of,
    zip_files,
)
from logos_writing.steps.draft import SECTION_ORDER, figure_titles, step_of
from logos_writing.steps.revision import RESPONSE_LETTER, inside, response_letter
from logos_writing.steps.signoff import (
    BYLINE,
    ai_statement,
    back_matter,
    body_placeholders,
    check,
    declared_of,
    disclosure_of,
    last_answer,
    printed_texts,
    put_back,
    render_files,
)
from logos_writing.style import words
from logos_writing.tokens import TOKEN
from logos_writing.tree import skeleton_manifest
from logos_writing.verify import recorded, verify_paper

DECIDING_STEPS = (
    "data_report",
    "evidence",
    "axis",
    "debate",
    "journal",
    "outline",
    "contracts",
    "draft_results",
    "draft_discussion",
    "draft_limitations",
    "draft_introduction",
    "draft_related_work",
    "draft_conclusion",
    "draft",
    "readback",
    "review",
)


TO_COMPLETE = "[[To be completed by the authors: {}]]"


def intended_use(frame) -> list[str]:
    """The statements of the model's intended use the claims carry, in their approved words."""
    return [
        st.approved_text or st.text
        for st in frame.statements.values()
        if st.statement_id.startswith("LIB-use") or st.statement_id.startswith("LIB-harm")
    ]


def limits_said(frame, paper: Paper | None = None) -> list[str]:
    """The limits the model card gives: those the paper states, in the words the researcher
    signed. The record's own words stand in only for a paper with no Limitations, and never with
    what the paper's writer is told of them ("warning: …; say it as a possibility": COIL run
    1356f196): a reviewer's note to the study's team, copied whole, told the card's reader that
    "Section 6 sets exploratory figures beside the confirmed results" (the joint paper)."""
    section = paper.section("limitations") if paper is not None else None
    if section is not None and section.paragraphs:
        return [reads(frame.polish(p.text), frame) for p in section.paragraphs]
    said = {
        x: recorded(st, frame)
        for st in frame.statements.values()
        if st.type == "limitation"
        for x in st.obligations
    }
    return list(
        dict.fromkeys(
            said.get(o.obligation_id) or o.what
            for o in frame.evidence.obligations
            if o.section == "limitations"
        )
    )


def package_files(
    ctx: RunContext, frame, paper: Paper, md: str, files: dict[str, bytes], feedback: Feedback
) -> list[str]:
    """The files a journal asks for besides the PDF, added to ``files``; returns what could not
    be built."""
    gaps: list[str] = []
    settings = ctx.settings
    files["source.zip"] = formats.source_zip(files)
    if settings.export_docx:
        images = {k: v for k, v in files.items() if k.endswith(".png")}
        doc, why = formats.docx(md, images, timeout=settings.compile_timeout)
        if doc is not None:
            files["paper.docx"] = doc
        else:
            gaps.append(f"the Word file was not built: {why}")
    pdf_files = {
        k: v
        for k, v in files.items()
        if k.endswith(".bib") or (k.startswith("figures/") and k.endswith(".pdf"))
    }
    if settings.line_numbers:
        built = compile_pdf(
            {**pdf_files, "paper.tex": review_version(files["paper.tex"].decode()).encode()},
            timeout=settings.compile_timeout,
        )
        if built.pdf is not None:
            files["review.pdf"] = built.pdf
        else:
            gaps.append("the version for reviewers was not built: " + "; ".join(built.errors))
    if settings.anonymize:
        blind = formats.anonymized(paper)
        files["anonymized.md"] = markdown(
            blind,
            frame.ledger,
            frame.sources,
            tables(frame.evidence),
            figure_titles(frame),
            polish=frame.polish,
            listed=prior_keys(ctx, frame),
        ).encode()
        built = compile_pdf(
            {**pdf_files, "paper.tex": blind_version(files["paper.tex"].decode()).encode()},
            timeout=settings.compile_timeout,
        )
        if built.pdf is not None:
            files["anonymized.pdf"] = built.pdf
        else:
            gaps.append("the anonymized version was not built: " + "; ".join(built.errors))
        files["title_page.md"] = (
            f"# {frame.polish(paper.title)}\n\n"
            + (paper.byline or AUTHOR_BLOCK.removeprefix("\\author{").removesuffix("}"))
            + "\n\n"
            + "\n".join(
                p.text
                for s in paper.back_matter
                if s.section_id in formats.IDENTIFYING
                for p in s.paragraphs
            )
            + "\n"
        ).encode()
    story = frame.story
    message = frame.statements.get(story.message) if story and story.message else None
    files["CoverLetter.md"] = letters.cover_letter(
        # the title as the paper prints it too: "3 Benchmarks" there, "Three Benchmarks" here
        paper.model_copy(update={"title": frame.polish(paper.title)}),
        # as the paper prints it: the letter said "were {{H1.verdict}}" (COIL run 1356f196)
        reads(message.approved_text or message.text, frame)
        if message
        else TO_COMPLETE.format("the main message in two sentences"),
        frame.profile.article_type,
    ).encode()
    memory = feedback.load(ctx, "review_memory") or {"rounds": []}
    first = memory["rounds"][0]["paper"] if memory["rounds"] else None
    reasons = {
        d["sentence_id"]: ", ".join(
            i["issue_id"] for i in r["issues"] if inside(d["sentence_id"], i.get("locator") or "~")
        )
        or f"round {r['round']}"
        for r in feedback.load(ctx, "changelog") or []
        for d in r.get("diff", [])
    }
    # a figure or a table is named as the paper numbers it, not by its mark
    named = numbering(paper, set(tables(frame.evidence)) | set(figure_titles(frame)))
    files["ChangesSinceLastVersion.md"] = letters.changes_since(
        Paper.model_validate(first) if first else None,
        paper,
        reasons,
        lambda text: reads(TOKEN.sub(lambda m: named.get(m[1], m[0]), text), frame),
    ).encode()
    return gaps


def lay_summary(ctx: RunContext, frame, paper: Paper) -> tuple[str | None, list[str]]:
    """The summary for readers outside the field, from the statements the paper carries: each
    sentence held to the lay form and the claim strengths, then read by the verifier against
    its statements. Only the sentences the verifier keeps are printed."""
    given = {
        k: v
        for k, v in frame.statements.items()
        if v.type in lay.LAY_TYPES and v.status != "blocked"
    }
    if not given:
        return None, ["lay summary: no finding, conclusion or limitation to summarise"]
    summary, left = ask(
        ctx,
        "lay-summary",
        role="stage",
        system=LAY,
        task={
            "kind": "lay_summary",
            "title": paper.title,
            "statements": statements_brief(given),
            "terms": frame.terms,
        },
        schema=lay.LaySummary,
        check=lambda s, final: lay.lay_problems(s, frame),
    )
    broken = {p.split(":", 1)[0] for p in left}
    held = lay.LaySummary(
        sentences=[s for n, s in enumerate(summary.sentences, 1) if f"lay.s{n}" not in broken]
        or summary.sentences
    )
    _, report = verify_paper(ctx, frame, lay.as_paper(held, paper.title), ask, rewrite=False)
    kept = [
        s.text
        for n, s in enumerate(held.sentences, start=1)
        if f"lay.s{n}" not in broken
        and report.checks.get(f"lay-1.s{n}", {}).get("check") in ("entailed", "speculative")
    ]
    if len(kept) < lay.LAY_MIN:
        return None, [
            f"lay summary: only {len(kept)} sentences passed the checks and the verifier "
            f"(at least {lay.LAY_MIN}): not written; the authors may write one"
        ]
    return lay.markdown(kept, paper.title), []


def research_decisions(ctx: RunContext) -> list[dict]:
    """Every scientific decision of the paper, as each stage recorded it, in the order taken: the
    question, the ways offered with what each rests on and what follows from it, the way taken,
    by whom and why. Shown with the package, so a reader sees what the researcher weighed."""
    from logos_writing.steps.evaluate import LIMIT_PLAN

    found: list[dict] = []

    def take(step: str, name: str = DECISIONS) -> None:
        if ctx.exists(step, name):
            data = ctx.read_json(step, name)
            rows = data.get("decisions") or ([data["decision"]] if data.get("decision") else [])
            found.extend(d for d in rows if isinstance(d, dict) and d.get("research"))

    take("data_report")
    take("axis")
    take("evaluate", LIMIT_PLAN)
    take("contracts")
    for section in SECTION_ORDER:
        take(step_of(section))
    return found


def upstream_issues(ctx: RunContext) -> dict[str, list[dict]]:
    """The issues of the record the paper could not resolve, by the stage that must resolve them,
    as the intake found them."""
    from logos_writing.steps.common import INTAKE_ISSUES

    found = (
        ctx.read_json("intake", INTAKE_ISSUES)["issues"]
        if ctx.exists("intake", INTAKE_ISSUES)
        else []
    )
    out: dict[str, list[dict]] = {}
    for i in found:
        if i.get("stage"):
            out.setdefault(i["stage"], []).append({k: v for k, v in i.items() if k != "stage"})
    return out


def research_decisions_markdown(taken: list[dict]) -> str:
    """The decisions as a reader of the package reads them."""
    lines = ["# Scientific decisions of the paper", ""]
    if not taken:
        return "\n".join(
            [*lines, "None was asked: no stage had a scientific decision to take.", ""]
        )
    lines += [
        "Each decision a stage of the paper took, the ways offered, and who chose and why. In a "
        "light run the assistant takes the recommended way and says why; the researcher may "
        "reopen it.",
        "",
    ]
    for d in taken:
        chosen = next((o for o in d["options"] if o["id"] == d["answer"]), {"label": d["answer"]})
        who = "the researcher" if d.get("by") == "researcher" else "the assistant"
        lines += [f"## {d['question']}", "", f"Decided by {who}: {chosen['label']}.", ""]
        if d.get("why"):
            lines += [f"Why: {d['why']}", ""]
        facts = {
            (f["name"], str(f.get("value")), f.get("ref") or ""): f
            for o in d["options"]
            for f in o.get("facts") or []
        }
        if facts:
            lines.append("The figures behind the ways offered, as code computed them:")
            lines += [
                f"- {f['name']}: {f.get('value')}" + (f" ({f['ref']})" if f.get("ref") else "")
                for f in facts.values()
            ]
            lines.append("")
        for o in d["options"]:
            mark = " (taken)" if o["id"] == d["answer"] else ""
            line = f"- {o['label'].rstrip('.')}{mark}"
            if o.get("consequence"):
                line += f". What follows: {o['consequence']}"
            if o.get("rests_on"):
                line += f". Rests on: {', '.join(o['rests_on'])}"
            lines.append(line)
        lines.append("")
    return "\n".join(lines)


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    pkg = package_of(ctx)
    gates_answered = feedback.load(ctx, "approvals") or []
    sign = last_answer(gates_answered, "G3")
    signature = (
        None
        if sign is None
        else Signature(sign["action"], sign.get("actor", ""), sign.get("at", ""))
    )
    ai = ai_statement(ctx, gates_answered)
    matter, placeholders = back_matter(pkg, ai, declarations_asked(ctx), declared_of(ctx))
    paper = Paper.model_validate(ctx.read_json("signoff", PAPER_JSON))
    paper = paper.model_copy(
        update={"back_matter": matter, "byline": declared_of(ctx).get(BYLINE, "")}
    )
    placeholders = body_placeholders(paper) + placeholders
    verifier = ctx.read_json("signoff", VERIFIER)
    # The printed document read whole once more, as sign-off read it.
    md, supplied, tex, _ = printed_texts(ctx, frame, pkg, paper, None)
    document = document_problems(frame, md, supplied, tex)
    readiness, rows, verification = check(
        ctx,
        frame,
        paper,
        placeholders,
        signature,
        verifier,
        feedback.load(ctx, STATE),
        feedback.load(ctx, DESK),
        decision_entries(feedback, ctx),
        approvers=(
            len(
                {
                    a.get("by") or a.get("actor")
                    for a in gates_answered
                    if a.get("gate") == "G3"
                    and a.get("action") == "approve"
                    and a.get("actor") == "user"
                }
            ),
            ctx.settings.required_approvers,
        ),
        document=document,
    )
    # what is open stands in the verification and the list of open issues, not in the paper
    md, files, compiled = render_files(ctx, frame, pkg, paper, None)
    format_gaps = package_files(ctx, frame, paper, md, files, feedback)
    frozen = ctx.read_json("evaluate", FROZEN)
    approvals = {
        "erp": {"erp_id": pkg.erp_id, "version": pkg.version, "status": pkg.status},
        "frozen_graph": frozen["sha256"],
        "mode": ctx.mode.value,
        "models": {
            "stage": ctx.request.models.stage.model,
            "review": ctx.request.models.review.model,
        },
        "gates": gates_answered,
        "decisions": [
            {"step": step, **d} for step in DECIDING_STEPS for d in decisions_of(ctx, step)
        ]
        + [
            {"step": "evaluate", **d}
            for d in research_decisions(ctx)
            if d.get("stop") == "D-limits-place"
        ],
        "drafts": feedback.load(ctx, "changelog") or [],
        "final": hashlib.sha256(
            json.dumps(paper.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest(),
        "status": readiness.status,
        "signature": (
            f"signed by {sign.get('by')} on {sign.get('at')}"
            if signature is not None and signature.signed
            else "not signed"
        ),
    }
    disclosure = disclosure_of(ai, matter)
    desk_state = feedback.load(ctx, DESK)
    # The references hold the studies the supplementary comparison names beside the cited ones:
    # what is missing of either is the authors' to complete.
    listed = {*cited_keys(paper), *prior_keys(ctx, frame)}
    cited = [x for x in frame.sources if x.key in listed]
    issues = open_issues(
        readiness,
        frame.candidates,
        conflicts_of(ctx),
        **desk_open_items(desk_state),
        sources=[f"{x.key}: {flag}" for x in cited for flag in x.flags]
        + [f"[[To be completed by the authors: {m}]]" for m in metadata_missing(cited)],
        threats=threat_checklist(ctx),
    )
    files["DisclosureDraft.md"] = disclosure.encode()
    files["ApprovalLedger.json"] = json.dumps(approvals, indent=2).encode()
    taken = research_decisions(ctx)
    files["ResearchDecisions.json"] = json.dumps({"decisions": taken}, indent=2).encode()
    files["ResearchDecisions.md"] = research_decisions_markdown(taken).encode()
    files["verification.json"] = json.dumps(verification, indent=2).encode()
    files["VerificationSheet.json"] = json.dumps({"rows": rows}, indent=2).encode()
    # a value is told as the paper prints it, never by its mark ("was {{A6c}} {{A6c.ci}}")
    issues = TOKEN.sub(lambda m: reads(m[0], frame), issues)
    files["OpenIssues.md"] = issues.encode()
    # The bank's draft entries this run bore out, for its admin to review first.
    files["BankFeedback.json"] = json.dumps(bank_feedback_of(ctx), indent=2).encode()
    # What the record gets wrong, for the stage that made it: writing never fixes the record.
    files["UpstreamIssues.json"] = json.dumps(upstream_issues(ctx), indent=2).encode()
    # The checks the researcher asked the experiment design for, after seeing the results.
    from logos_writing.steps.axis import THREAT_TABLE, check_amendments

    table = (
        ctx.read_json("axis", THREAT_TABLE).get("threats") or []
        if ctx.exists("axis", THREAT_TABLE)
        else []
    )
    files["AmendmentRequests.json"] = json.dumps(
        {"requests": check_amendments(taken, table)}, indent=2
    ).encode()
    tree = tree_of(ctx)
    if tree is not None:
        manifest = skeleton_manifest(
            tree,
            pkg.provenance.model_dump(mode="json"),
            feedback.load(ctx, STATE) or {},
            feedback.load(ctx, "approvals") or [],
        )
        files["ManuscriptSkeleton.json"] = json.dumps(manifest, indent=2).encode()
    files["VerifierReport.json"] = json.dumps(verifier, indent=2).encode()
    # The plans as their locks left them: the paper words them, and a reader checks the words.
    plans = locked_plans_of(ctx)
    files.update(plans)
    files["Supplementary.md"] = supplement.supplementary(
        frame.evidence,
        prior_rows(ctx, frame),
        frame.aside,
        prior_summary(ctx, frame),
        plans,
    ).encode()
    # a comparison of groups of rows made no model to hand over with a card
    if fits_models(frame.evidence.pkg.protocol.specification):
        files["ModelCard.md"] = supplement.model_card(
            frame.evidence,
            intended_use(frame),
            limits_said(frame, paper),
        ).encode()
    files["Datasheet.md"] = supplement.datasheet(frame.evidence).encode()
    lay_gaps: list[str] = []
    if ctx.settings.lay_summary:
        text, lay_gaps = lay_summary(ctx, frame, paper)
        if text:
            files[lay.LAY_SUMMARY] = text.encode()
    files["ReportingChecklist.md"] = reporting.markdown(
        reporting.checklist(paper, frame, paper.back_matter)
    ).encode()
    log = feedback.load(ctx, "changelog") or []
    if log:
        files[RESPONSE_LETTER] = response_letter(
            log,
            latest(decision_entries(feedback, ctx)),
            ctx.read_json("review", ISSUES)["issues"] if ctx.exists("review", ISSUES) else (),
            put_back(ctx),
        ).encode()
    if desk_state and desk_state.get("rounds"):
        files[LETTER_MD] = letter_markdown(desk_state["rounds"]).encode()
        files[LETTER_JSON] = json.dumps(
            {"schema": LETTER_SCHEMA, "rounds": desk_state["rounds"]}, indent=2
        ).encode()
    low, high = frame.profile.total_words
    files["SubmissionChecklist.md"] = letters.submission_checklist(
        status=readiness.status,
        words=(sum(words(p.text) for x in paper.sections for p in x.paragraphs), low, high),
        reporting=reporting.summary(reporting.checklist(paper, frame, paper.back_matter)),
        placeholders=placeholders,
        files=sorted([*files, "paper.md"]),
        sources_to_check=sum(len(x.flags) for x in cited),
    ).encode()
    outputs: dict = {
        PAPER: md,
        VERIFICATION: verification,
        APPROVALS: approvals,
        DISCLOSURE: disclosure,
        PAPER_JSON: paper.model_dump(mode="json"),
        OPEN_ISSUES: issues,
        SHEET: {"rows": rows},
        PACKAGE_ZIP: zip_files(files),
    }
    gaps = [f"{r.gate} ({r.owner}): {r.message}" for r in readiness.reasons] + format_gaps
    gaps += lay_gaps
    if compiled.pdf is not None:
        outputs[PDF] = compiled.pdf
    else:
        gaps.append("the PDF was not built: " + "; ".join(compiled.errors))
    stage_event(
        ctx,
        "exported",
        {
            "status": readiness.status,
            "open_items": len(readiness.reasons),
            "signed": signature is not None and signature.signed,
            "pdf": compiled.pdf is not None,
        },
        summary=f"Exported as {readiness.status}"
        + (f" with {len(readiness.reasons)} open items" if readiness.reasons else ""),
    )
    return StepResult(outputs=outputs, gaps=gaps)
