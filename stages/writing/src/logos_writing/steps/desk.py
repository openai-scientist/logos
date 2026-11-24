"""The desk screen at the start of S14: the editor reads the draft before any reviewer does, the
first time the draft arrives and after each time it went back. The rules are in
``logos_writing.desk``; this runs them in a step: the model call, the questions, the letter and
the state a send back leaves for the stages it reruns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from logos_engine import AskOption, RunContext

from logos_writing import desk as d
from logos_writing.exhibits import tables
from logos_writing.feedback import Feedback
from logos_writing.package import reporting
from logos_writing.paper import Frame, Paper
from logos_writing.prompts import DESK
from logos_writing.render import markdown, reader_text
from logos_writing.steps.common import (
    FIT_REPORT,
    STORY_PLAN,
    WORDING,
    ask,
    planned_paragraphs,
    stage_event,
)
from logos_writing.steps.draft import SECTION_ORDER, figure_titles, step_of, written_of
from logos_writing.steps.signoff import body_placeholders, paper_gates, reporting_rows
from logos_writing.story import StoryPlan, story_brief

#: The questions one run of the review stage may ask; the editor's count against them.
DESK_ASKS_LEFT = 3


@dataclass
class Screen:
    """What the editor decided, for the review step to act on."""

    outcome: str
    #: The step a send back reruns from; "signoff" when the paper skips review.
    next: str | None = None
    asked: int = 0
    #: For the reviewers: the notes, and what the record says of each design concern.
    notes: list[str] = field(default_factory=list)
    design: list[str] = field(default_factory=list)
    #: Fatal reasons sent on to review all the same: blocking issues no review can settle.
    open_fatal: list[dict] = field(default_factory=list)
    #: Why review did not run, when it did not.
    stop: list[str] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)

    @property
    def sent(self) -> bool:
        return self.outcome.startswith("send") or self.outcome == "skipped"


def _fresh() -> dict:
    return {
        "rounds": [],
        "hold": None,
        "blockers": [],
        "open_fatal": [],
        "concerns": [],
        "record_owner": [],
        "notes": [],
        "design": [],
        "redo": None,
        "snapshot": None,
    }


def returns_before(state: dict, attempt: int) -> int:
    """The send backs of earlier attempts: a step that reruns after a pause counts none twice."""
    return sum(r["outcome"] == "return" and r["attempt"] < attempt for r in state["rounds"])


def target_step(fix: str, sections: list[str]) -> str:
    """The step a send back reruns from: the claims, the plan, or the first section to write
    again (the title and abstract alone: the front matter)."""
    if fix in ("evaluate", "contracts"):
        return fix
    written = [s for s in SECTION_ORDER if s in sections]
    return step_of(written[0]) if written else "draft"


def snapshot(ctx: RunContext, paper: Paper) -> dict:
    """What a send back keeps: the plan and every section as they were, so only what the editor
    named is planned and written again."""
    sections = {
        sid: w.model_dump(mode="json")
        for sid in SECTION_ORDER
        if (w := written_of(ctx, sid)) is not None
    }
    wording = (
        ctx.read_json(step_of("discussion"), WORDING)
        if ctx.exists(step_of("discussion"), WORDING)
        else None
    )
    return {
        "paragraphs": planned_paragraphs(ctx),
        "sections": sections,
        "wording": wording,
        "paper": paper.model_dump(mode="json"),
    }


def _ask(
    ctx: RunContext, question: str, options: list[tuple[str, str]], recommended: str, why: str
) -> tuple[str, str, str]:
    answer = ctx.ask(
        question,
        [AskOption(id=i, label=label) for i, label in options],
        recommended,
        why,
        action="desk_decision",
    )
    return answer.option_id, answer.by, getattr(answer, "text", "") or ""


def screen(ctx: RunContext, feedback: Feedback, paper: Paper, frame: Frame) -> Screen:
    state = {**_fresh(), **(feedback.load(ctx, d.STATE) or {})}
    state["rounds"] = [r for r in state["rounds"] if r["attempt"] < ctx.attempt]
    round_ = len(state["rounds"]) + 1
    if not ctx.settings.desk_screen:
        letter = {"round": round_, "attempt": ctx.attempt, "outcome": "skipped", "reasons": []}
        state["rounds"].append(letter)
        feedback.save(ctx, d.STATE, state)
        return Screen("skipped", outputs=_letter_outputs(state))
    pkg = frame.evidence.pkg
    returns = returns_before(state, ctx.attempt)
    diagnostic = ctx.settings.desk_diagnostic_review

    # 1. Form: the shared gates, as sign-off will run them (the verifier has not run yet).
    gates = paper_gates(ctx, frame, paper, body_placeholders(paper), None, None)
    failed = [g for g in gates if g.level == "fatal" and g.status == "failed"]
    form = [r for g in failed if g.owner == "system" and g.fix_at for r in d.from_gate(g)]
    form_lines = [f"{g.title}: {p}" for g in failed for p in g.problems]

    # 2. Journal fit: read, never built here.
    profile = frame.profile
    journal: dict[str, Any] = {"profile": profile.profile_id}
    if profile.aims_scope is None:
        journal["scope"] = "not_checked"
        journal["scope_line"] = "Journal fit not checked: no journal profile."
    else:
        journal["scope_line"] = "Scope checked against the journal's aims and scope."
    article: list[d.Checked] = []
    if profile.article_types and profile.article_type not in profile.article_types:
        article.append(
            d.Checked(
                criterion="scope",
                severity="flag",
                issue=f"the journal does not take the article type {profile.article_type!r}; "
                f"it takes {', '.join(profile.article_types)}",
                reason_type="journal",
                evidence=[{"locator": "journal", "quote": profile.article_type}],
                evidence_checked=[True],
                source="code",
            )
        )
    if ctx.exists("journal_fit", FIT_REPORT):
        journal["exceptions"] = ctx.read_json("journal_fit", FIT_REPORT).get("exceptions", [])

    rows = reporting_rows(ctx, frame, paper)

    # 3. The editorial screen: one call, every reason quoted.
    show = reader_text(
        paper,
        frame.ledger,
        frame.sources,
        set(tables(frame.evidence)) | set(figure_titles(frame)),
        frame.polish,
    )
    read = d.reading(paper, show, profile.aims_scope)
    view = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        ids=True,
        polish=frame.polish,
    )
    story = story_brief(
        StoryPlan.model_validate(ctx.read_json("outline", STORY_PLAN)), frame.statements
    )
    checks = [0]

    def problems(out: d.DeskDecision, _final: bool) -> list[str]:
        checks[0] += 1
        # A quote that is not at its place goes back once; after that code weighs the reason.
        return d.desk_problems(out, read, profile, quotes=checks[0] == 1)

    model, left = ask(
        ctx,
        f"desk-{round_}",
        role="review",
        system=DESK,
        task={
            "kind": "desk",
            "manuscript": view,
            "journal": {
                "article_type": profile.article_type,
                "sections": [
                    {"section": s.heading, "required": s.required, "words": list(s.words)}
                    for s in profile.sections
                ],
                "abstract_words": list(profile.abstract_words),
                "aims_scope": profile.aims_scope,
                "requirements": [
                    q.model_dump() for q in profile.submission_requirements if q.check == "editor"
                ],
            },
            "readers": story.get("reader", {}),
            "reporting_checklist": reporting.summary(rows),
            "form_problems": form_lines,
            "cards_missing": not frame.cards,
        },
        schema=d.DeskDecision,
        check=problems,
    )
    planned = {p["paragraph_id"]: p for p in planned_paragraphs(ctx)}
    reasons: list[d.Checked] = []
    mismatch: list[d.Checked] = []
    for r in model.reasons:
        c = d.check_reason(r, read, frame, pkg)
        if r.criterion == "requirement":
            req = next(
                (q for q in profile.submission_requirements if q.req_id == r.requirement_id), None
            )
            if r.answer != "not_met":
                c.severity = "ok"
            elif req is not None and req.fixable_by_writing:
                c.severity, c.fix_at = "fatal", c.fix_at or "contracts"
            else:
                c.severity, c.route, c.kind = "note", "author", "journal_requirement"
        if c.erp_check == "design_ok":
            m = d.record_mismatch(c, r, read, frame, pkg, planned)
            if m is not None:
                mismatch.append(m)
        reasons.append(d.correct_fix_at(c, read, frame))
    conflicts = []
    for c in reasons:
        x = d.code_conflict(c, read, frame)
        if x is not None:
            c.severity, c.downgraded = "note", "code-sentences"
            conflicts.append(x)
    blockers = conflicts + [m for m in mismatch if m.severity == "critical"]
    reasons += article

    # 4. Design: what the record lacks, whether or not the model raised anything.
    essential = d.essential_gaps(pkg)
    design = [c for c in reasons if c.erp_check in ("design_flawed", "undecidable")]
    off_scope = [
        c
        for c in reasons
        if c.reason_type == "journal" and c.severity == "flag" and c.evidence_status == "verified"
    ]
    fatal = form + [c for c in reasons if c.fatal] + [m for m in mismatch if m.fatal]
    concerns = [
        f"{c.criterion}: {c.issue} (the editor's quote did not check out; confirm or dismiss)"
        for c in reasons
        if c.evidence_status == "unverified"
    ]
    concerns += [
        f"{c.topic}: {c.issue} ({c.erp_fact}; a question of meaning: confirm or dismiss)"
        for c in design
        if c.erp_check == "undecidable"
    ]
    record_owner = [d.gap_line(e) for e in essential]
    record_owner += [
        f"{c.topic}: {c.issue} ({c.erp_fact})" for c in reasons if c.erp_check == "silent-minor"
    ]
    record_owner += [c.issue for c in reasons if c.kind == "journal_requirement"]

    # 5. The decision: code decides; a person decides what the record cannot settle.
    questions: list[dict] = []
    asked = 0
    outcome: str | None = None
    hold: dict | None = None
    if design or essential or off_scope:
        flawed = any(c.erp_check == "design_flawed" for c in design)
        stop_first = flawed or bool(off_scope) or (bool(essential) and not diagnostic)
        detail = (
            [f"design: {c.topic}, {c.erp_check}: {c.issue} ({c.erp_fact})" for c in design]
            + [f"record: {d.gap_line(e)}" for e in essential]
            + [f"journal: {c.issue}" for c in off_scope]
        )
        choice, by, text = _ask(
            ctx,
            "The editor would hold this paper before review: "
            + "; ".join(detail)
            + ". Stop review for the owner of the design, the record or the journal choice, or "
            "send it to the reviewers with these concerns?",
            [
                (
                    "stop",
                    "Stop review: the design, the record or the journal choice needs its owner "
                    "first",
                ),
                (
                    "valid",
                    "Send to the reviewers; I record why the concern does not stop the paper",
                ),
            ],
            "stop" if stop_first else "valid",
            "Stopping finishes the paper as a draft that names what is missing and who must act; "
            "sending lets the reviewers read it with the concerns on record, and the paper stays a "
            "draft until they are settled.",
        )
        asked += 1
        questions.append(
            {
                "stop": "K14-hold",
                "question": "hold",
                "answer": choice,
                "by": by,
                "why": text,
                "details": detail,
            }
        )
        if choice == "stop":
            if design:
                outcome, owner, code = "stopped_design", "experiment", "design-flaw"
            elif essential:
                outcome, owner, code = "stopped_record", "experiment", "record-incomplete"
            else:
                outcome, owner, code = "stopped_journal", "researcher", "journal-mismatch"
            hold = {"owner": owner, "problems": [f"{code}: {x}" for x in detail]}
        elif diagnostic and by == "agent" and essential:
            hold = {
                "owner": "researcher",
                "problems": [
                    "diagnostic-review: sent to reviewers without an editor's approval; "
                    + "; ".join(detail)
                ],
            }
    target = None
    if outcome is None and fatal:
        fix = d.earliest(fatal) or "draft"
        sections, front = d.redo_of([r for r in fatal if r.fix_at == fix] or fatal)
        target = target_step(fix, sections)
        listing = "; ".join(r.line() for r in fatal)
        if returns < ctx.settings.desk_returns and ctx.passes_left(target) > 0:
            choice, by, _ = _ask(
                ctx,
                f"The editor returns the manuscript with {len(fatal)} fatal reason"
                f"{'s' if len(fatal) != 1 else ''}: {listing}. Fix it first?",
                [
                    ("fix", "Fix it as the editor asks"),
                    ("send", "Send it to the reviewers as it is"),
                ],
                "fix",
                f"Fixing reruns the paper from {target}, only the parts named; sending keeps each "
                "fatal reason open as a blocking issue no review can settle.",
            )
            asked += 1
            questions.append({"stop": "K14-desk", "question": "return", "answer": choice, "by": by})
            if choice == "send":
                outcome = "send_by_researcher"
            else:
                outcome = "return"
                state["redo"] = {
                    "target": target,
                    "fix_at": fix,
                    "sections": sections,
                    "front": front,
                    "all": fix == "evaluate",
                    "comments": [r.as_json() | {"line": r.line()} for r in fatal],
                }
                state["snapshot"] = snapshot(ctx, paper)
        else:
            choice, by, _ = _ask(
                ctx,
                f"The editor has no send back left and {len(fatal)} fatal reason"
                f"{'s' if len(fatal) != 1 else ''} remain: {listing}. Stop review, or send it "
                "to the reviewers with them open?",
                [
                    ("stop", "Stop review and finish as a draft"),
                    ("send", f"Send to the reviewers with {len(fatal)} open fatal reasons"),
                ],
                "send" if diagnostic else "stop",
                "What is left sits in the claims or the plan, which review and revision cannot "
                "change; an agent's assumption does not stand in for an editor's decision.",
            )
            asked += 1
            questions.append({"stop": "K14-final", "question": "final", "answer": choice, "by": by})
            if choice == "send":
                outcome = "send_with_open_fatal"
                if diagnostic and by == "agent":
                    hold = {
                        "owner": "researcher",
                        "problems": [
                            "diagnostic-review: sent to reviewers without an editor's approval "
                            f"with {len(fatal)} open fatal reasons"
                        ],
                    }
            else:
                outcome = "stopped_fatal"
                hold = {
                    "owner": "system",
                    "problems": [f"desk-fatal-unresolved: {r.line()}" for r in fatal],
                }
    if outcome is None:
        outcome = "send"

    # 6. Routing and the record of it.
    open_fatal = (
        [r.as_json() | {"line": r.line()} for r in fatal]
        if outcome in ("send_by_researcher", "send_with_open_fatal")
        else []
    )
    notes = [
        f"{c.criterion}: {c.issue}"
        for c in reasons
        if c.severity in ("note", "flag") and c.effective and not c.erp_check
    ]
    design_lines = [
        f"{c.topic}: {c.erp_check}; {c.erp_fact}. Concern: {c.issue}"
        for c in reasons
        if c.erp_check
    ] + [f"essential, {e.item}: {d.gap_line(e)}" for e in essential]
    all_reasons = form + reasons + mismatch + conflicts
    letter = {
        "round": round_,
        "attempt": ctx.attempt,
        "summary": d.summary_of(outcome, len(fatal), len(notes), target),
        "outcome": outcome,
        "target": target if outcome == "return" else None,
        "gate_fatal": form_lines,
        "journal": journal,
        "model": model.model_dump(mode="json"),
        "model_left": left,
        "reasons": [r.as_json() for r in all_reasons],
        "essential": [d.gap_line(e) for e in essential],
        "essentials": [e.as_json() for e in d.essentials(pkg)],
        "essentials_version": d.ESSENTIALS_VERSION,
        "pipeline": d.task_of(pkg),
        "questions": questions,
        "diagnostic": bool(hold and hold["problems"][0].startswith("diagnostic-review")),
        "checklist": reporting.summary(rows),
    }
    state["rounds"].append(letter)
    state.update(
        hold=hold,
        blockers=[{"issue": b.issue, "route": b.route, "kind": b.kind} for b in blockers],
        open_fatal=open_fatal,
        concerns=concerns,
        record_owner=record_owner,
        notes=notes,
        design=design_lines,
    )
    if outcome != "return":
        state["redo"] = None
    feedback.save(ctx, d.STATE, state)
    by_type = {
        t: sum(r.reason_type == t and r.fatal for r in all_reasons)
        for t in ("technical", "editorial", "scientific", "integrity", "journal")
    }
    stage_event(
        ctx,
        "desk_decided",
        {
            "round": round_,
            "outcome": outcome,
            "fatal": len(fatal),
            "flags": sum(r.severity == "flag" for r in reasons),
            "notes": len(notes),
            "by_type": by_type,
            "target": letter["target"],
        },
        summary=letter["summary"],
    )
    return Screen(
        outcome,
        next=target
        if outcome == "return"
        else "signoff"
        if outcome.startswith("stopped")
        else None,
        asked=asked,
        notes=notes,
        design=design_lines,
        open_fatal=open_fatal,
        stop=hold["problems"] if hold and outcome.startswith("stopped") else [],
        outputs=_letter_outputs(state),
    )


def _letter_outputs(state: dict) -> dict[str, Any]:
    return {
        d.LETTER_JSON: {"schema": d.LETTER_SCHEMA, "rounds": state["rounds"]},
        d.LETTER_MD: d.letter_markdown(state["rounds"]),
    }


def carried(feedback: Feedback, ctx: RunContext) -> Screen:
    """In a later review round the editor does not read again: what its letter still holds."""
    state = {**_fresh(), **(feedback.load(ctx, d.STATE) or {})}
    last = state["rounds"][-1]["outcome"] if state["rounds"] else "skipped"
    return Screen(
        last,
        notes=state["notes"],
        design=state["design"],
        open_fatal=state["open_fatal"],
        outputs=_letter_outputs(state) if state["rounds"] else {},
    )
