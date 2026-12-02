"""S15 Issue-Guided Revision & Reverification: patch only the sentences the issues touch, show each
change as a semantic diff, rerun the checks the changes affect, and snapshot the new draft. An
issue that needs a new analysis is sent back to the experiment run, never answered in prose.
Review rounds are capped by the settings."""

from __future__ import annotations

import difflib
import hashlib
import json
from collections import Counter
from typing import Literal

from logos_contract import RevisionItem
from logos_engine import RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing import craft, decisions, style
from logos_writing.edits import SENTENCE_NO, Faults, broken_form
from logos_writing.exhibits import tables
from logos_writing.feedback import Feedback
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Front,
    Paper,
    ParagraphContract,
    SectionDraft,
    draft_problems,
    free_sections,
    front_problems,
    new_problems,
    paragraph_problems,
    restated_elsewhere,
    said_once_problems,
    section_length_problems,
    unify_scales,
    with_placeholder,
)
from logos_writing.prompts import ADJUDICATE_REBUTTAL, REVISE
from logos_writing.render import markdown
from logos_writing.steps.common import (
    CHANGE_LOG,
    DRAFT_2,
    ISSUES,
    PACKAGE_ZIP,
    PAPER,
    PAPER_JSON,
    ask,
    brief,
    case_of,
    frame_of,
    ledger_lines,
    out_of_time,
    sources_brief,
    stage_event,
    statements_brief,
)
from logos_writing.steps.draft import figure_titles, neutralize, unchecked_paper
from logos_writing.steps.guard import faults_of
from logos_writing.steps.readback import contracts_of
from logos_writing.tokens import cite_keys, token_keys
from logos_writing.verbalize import CODE_SECTIONS

SCHEMA = "writing.paper/v1"
RESPONSE_LETTER = "ResponseLetter.md"
BEFORE, AFTER = "draft_before.md", "draft_after.md"


class Response(BaseModel):
    issue_id: str
    outcome: str = Field(description="fixed, rebutted, not_fixed or needs_author")
    note: str = ""
    evidence_ref: str = Field(
        default="",
        description="For rebutted: the sentence id, statement id or ledger key that shows the "
        "issue does not hold",
    )
    support_span: str = Field(
        default="", description="For rebutted: the words of that evidence, copied exactly"
    )


class SectionRevision(BaseModel):
    paragraphs: list[DraftParagraph] = Field(min_length=1)
    responses: list[Response]


class FrontRevision(BaseModel):
    title: str = Field(min_length=10)
    abstract: str = Field(min_length=1)
    responses: list[Response]


def section_of(locator: str, paper: Paper) -> str | None:
    if locator in ("title", "abstract"):
        return "front"
    pid = locator.split(".s", 1)[0]
    for s in paper.sections:
        if locator == s.section_id or any(p.paragraph_id == pid for p in s.paragraphs):
            return s.section_id
    return None


def semantic_diff(before: DraftParagraph, after: DraftParagraph) -> list[dict]:
    """What each changed sentence now says differently: values, citations, claim strength."""
    out = []
    for i in range(max(len(before.sentences), len(after.sentences))):
        b = before.sentences[i].text if i < len(before.sentences) else ""
        a = after.sentences[i].text if i < len(after.sentences) else ""
        if a == b:
            continue
        kb, ka = {k for k, _ in token_keys(b)}, {k for k, _ in token_keys(a)}
        cb, ca = set(cite_keys(b)), set(cite_keys(a))
        out.append(
            {
                "sentence_id": f"{after.paragraph_id}.s{i + 1}",
                "values_added": sorted(ka - kb),
                "values_removed": sorted(kb - ka),
                "citations_added": sorted(ca - cb),
                "citations_removed": sorted(cb - ca),
                "strength": [style.strength_of(b), style.strength_of(a)],
            }
        )
    return out


def _responses(responses: list[Response], issues: list[dict]) -> list[str]:
    wanted = {i["comment_id"] for i in issues}
    given = {r.issue_id for r in responses}
    problems = []
    if wanted - given:
        problems.append(f"answer every issue: missing {sorted(wanted - given)}")
    problems += [
        f"{r.issue_id}: {r.outcome} needs a note saying why"
        for r in responses
        if r.outcome != "fixed" and not r.note.strip()
    ]
    problems += [
        f"{r.issue_id}: outcome is fixed, rebutted, not_fixed or needs_author"
        for r in responses
        if r.outcome not in OUTCOMES
    ]
    problems += [
        f"{r.issue_id}: a rebuttal names its evidence (evidence_ref) and copies its words "
        "(support_span)"
        for r in responses
        if r.outcome == "rebutted" and not (r.evidence_ref.strip() and r.support_span.strip())
    ]
    return problems


OUTCOMES = ("fixed", "rebutted", "not_fixed", "needs_author")


def text_at(paper: Paper, locator: str) -> str | None:
    texts = dict(paper.texts()) | {sid: s.text for sid, s in paper.sentences()}
    texts |= {s.section_id: " ".join(p.text for p in s.paragraphs) for s in paper.sections}
    return texts.get(locator) or texts.get(locator.split(".s", 1)[0])


def checked(responses: list[Response], issues: list[dict], before: Paper, after: Paper):
    """A response as code reads it: "fixed" only when the text the issue points to changed."""
    out = []
    for r in responses:
        loc = issue_locator(issues, r.issue_id)
        if r.outcome == "fixed" and loc and text_at(before, loc) == text_at(after, loc):
            r = r.model_copy(
                update={
                    "outcome": "not_fixed",
                    "note": "said fixed, but the text there did not change",
                }
            )
        out.append(r)
    return out


def response_letter(log: list[dict]) -> str:
    """The point-by-point answer to the reviewers, as authors send a journal: each issue, the
    answer, and where the text changed or why it did not."""
    lines = ["# Response to the reviewers", ""]
    for r in log:
        lines += [f"## Round {r['round']}", ""]
        if not r["issues"]:
            lines += ["No issue for the revision in this round.", ""]
        changed = {d["sentence_id"] for d in r.get("diff", [])}
        for i in r["issues"]:
            where = sorted(s for s in changed if s.startswith(i.get("locator", "") or "~"))
            lines.append(
                f"- **{i['issue_id']}** ({i['reviewer']}, {i['severity']}) at "
                f"{i.get('locator', 'paper')}: {i.get('issue', '')}"
            )
            answer = i.get("outcome") or "not answered"
            detail = i.get("note") or ""
            if answer == "fixed":
                detail = "changed: " + (", ".join(where) if where else i.get("locator", ""))
            if answer == "rebutted" and i.get("evidence_ref"):
                detail += f" Evidence: {i['evidence_ref']}, “{i.get('support_span', '')}”."
            lines.append(f"  - Response: {answer}. {detail}".rstrip())
        for a in r.get("requested_analyses", []):
            lines.append(
                f"- {a['issue_id']}: needs a new analysis from the experiment: {a['analysis']}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def revise_free_section(
    ctx: RunContext,
    paper: Paper,
    section_id: str,
    issues: list[dict],
    frame: Frame,
    round_: int,
    faults: Faults | None = None,
    rulings: dict[str, str] | None = None,
) -> tuple[Paper, list[Response], list[dict], list[str]]:
    """A section written free, revised a paragraph at a time by its own editor (spec 15, 5.6):
    each issue goes to the paragraph it names, or that holds the words it quotes, with what it
    asks as the paragraph's first rule; a revision is kept when no sentence of it is refused at
    two looks and the paper keeps every rule it kept. The researcher's rulings on sentences the
    checker refuses (given at sign-off, with why) let those words stand, recorded as ruled."""
    from logos_writing.free import Judge, reads, revise_paragraph
    from logos_writing.steps.common import record_sections

    section = paper.section(section_id)
    assert section is not None
    judge = Judge(
        ctx,
        frame,
        list(record_sections(ctx, frame.evidence, frame.sources, frame.profile).values()),
    )
    by_paragraph: dict[str, list[dict]] = {}
    unplaced: list[dict] = []
    for i in issues:
        pid = _paragraph_of(i["locator"])
        if section_paragraph(paper, section_id, pid) is None:
            quoted = (i.get("quote") or "").strip()
            pid = next(
                (
                    p.paragraph_id
                    for p in section.paragraphs
                    if quoted and quoted in " ".join(reads(x.text, frame) for x in p.sentences)
                ),
                "",
            )
        if pid:
            by_paragraph.setdefault(pid, []).append(i)
        else:
            unplaced.append(i)
    responses = [
        Response(
            issue_id=i["comment_id"],
            outcome="not_fixed",
            note="it names no paragraph of the section, and quotes none of its words",
        )
        for i in unplaced
    ]
    diffs: list[dict] = []
    left: list[str] = []
    for pid, mine in by_paragraph.items():
        ctx.checkpoint()
        para = section_paragraph(paper, section_id, pid)
        asks = [
            f"{i['issue']}" + (f" {i['suggestion']}" if i.get("suggestion") else "") for i in mine
        ]

        def guard(p: DraftParagraph, paper=paper) -> str | None:
            return (
                broken_form(faults(paper), paper.replace_paragraph(p), faults) if faults else None
            )

        new, why = revise_paragraph(
            ctx,
            frame,
            paper,
            para,
            asks,
            f"revise-{round_}-{pid}",
            guard=guard,
            judge=judge,
            rulings=rulings,
        )
        if why or new is para:
            note = why[0] if why else "the revision changed nothing"
            responses += [
                Response(issue_id=i["comment_id"], outcome="not_fixed", note=note) for i in mine
            ]
            left += why
            continue
        diffs += semantic_diff(para, new)
        paper = paper.replace_paragraph(new)
        responses += [answered(i, para, new, frame) for i in mine]
    return paper, responses, diffs, left


def answered(issue: dict, before: DraftParagraph, after: DraftParagraph, frame: Frame) -> Response:
    """Whether a revision answered an issue, by a test of the text, never by the reviser's word:
    the words the issue quotes no longer stand as they did. An issue that quotes nothing is
    answered by the change it was given to."""
    from logos_writing.free import reads

    quoted = " ".join((issue.get("quote") or "").split())
    if quoted:
        then = " ".join(" ".join(reads(x.text, frame) for x in before.sentences).split())
        now = " ".join(" ".join(reads(x.text, frame) for x in after.sentences).split())
        if quoted in then and quoted in now:
            return Response(
                issue_id=issue["comment_id"],
                outcome="not_fixed",
                note="the words it quotes still stand in the revised paragraph",
            )
    return Response(issue_id=issue["comment_id"], outcome="fixed")


#: Where the researcher's rulings on sentences the checker refuses are kept: each the printed
#: words of one sentence and why they stand, given at sign-off.
RULINGS = "rulings"


def rulings_of(ctx: RunContext, feedback: Feedback) -> dict[str, str]:
    return {
        x["sentence"]: x["why"]
        for x in feedback.load(ctx, RULINGS) or []
        if x.get("sentence") and x.get("why")
    }


def revise_section(
    ctx: RunContext,
    paper: Paper,
    section_id: str,
    issues: list[dict],
    frame: Frame,
    contracts: dict[str, ParagraphContract],
    round_: int,
    faults: Faults | None = None,
) -> tuple[Paper, list[Response], list[dict], list[str]]:
    """``faults``: the guard of every change to the text; a paragraph whose revision leaves the
    paper with a fault it did not have stays as it was."""
    section = paper.section(section_id)
    assert section is not None
    mine = [contracts[p.paragraph_id] for p in section.paragraphs if p.paragraph_id in contracts]
    carried = {x for c in mine for x in c.statements}

    long_enough = not section_length_problems(section_id, section.paragraphs, frame)

    repeats_before = set(repeats_of(paper, section_id, frame))
    base = faults(paper) if faults is not None else None
    # The paragraphs an issue names: the others stay as they are. An issue that names the
    # section and no paragraph of it leaves every paragraph open to the revision.
    ids = {p.paragraph_id for p in section.paragraphs}
    named = {_paragraph_of(i["locator"]) for i in issues}
    only = named if named <= ids else None
    # What the section's own rules found before the revision: a revision is held to adding
    # none, as each paragraph is when it is taken, so a fault the section already had never
    # sends a patch that answers its issue back to be written again.
    stood = _unnumbered(draft_problems(SectionDraft(paragraphs=section.paragraphs), mine, frame))

    def check(out: SectionRevision, final: bool) -> list[str]:
        given = [p for p in out.paragraphs if only is None or p.paragraph_id in only]
        candidate = paper
        for p in given:
            if candidate.paragraph(p.paragraph_id) is not None:
                candidate = candidate.replace_paragraph(p)
        after = candidate.section(section_id)
        whole = after.paragraphs if after is not None else out.paragraphs
        short = section_length_problems(section_id, whole, frame) if long_enough else []
        broke = list((faults(candidate) - base).elements()) if faults is not None else []
        added = _unnumbered(draft_problems(SectionDraft(paragraphs=whole), mine, frame)) - stood
        return (
            list(added)
            + [f"length: {p}" for p in short]
            + [x for x in repeats_of(candidate, section_id, frame) if x not in repeats_before]
            + [f"the revision breaks what the paper kept: {x}" for x in dict.fromkeys(broke)]
            + _responses(out.responses, issues)
        )

    out, left = ask(
        ctx,
        f"revise-{round_}-{section_id}",
        role="stage",
        system=REVISE,
        task={
            "kind": "revise",
            "section_id": section_id,
            "paragraphs": [p.model_dump(mode="json") for p in section.paragraphs],
            "contracts": [c.model_dump(mode="json") for c in mine],
            "issues": issues,
            **({"revise_only": sorted(only)} if only is not None else {}),
            "statements": statements_brief(
                {k: v for k, v in frame.statements.items() if k in carried}
            ),
            "ledger": ledger_lines(frame.evidence),
            "study": brief(frame.evidence, case_of(ctx)),
            "sources": sources_brief(
                [s for s in frame.sources if any(s.key in c.cites for c in mine)]
            ),
        },
        schema=SectionRevision,
        check=check,
    )
    by_id = {p.paragraph_id: p for p in out.paragraphs}
    diffs = []
    kept: dict[str, str] = {}
    revised = paper
    for p in section.paragraphs:
        new = by_id.get(p.paragraph_id)
        if new is None or (only is not None and p.paragraph_id not in only):
            continue  # a paragraph no issue names stays as it was, whatever the writer gave
        new = with_placeholder(
            new.model_copy(
                update={
                    "sentences": [
                        s.model_copy(update={"text": neutralize(s.text, frame), "origin": "model"})
                        for s in new.sentences
                    ]
                }
            ),
            frame,
        )
        # A revision answers an issue without breaking a rule the paragraph kept: a patch with a
        # hard-rule problem the paragraph it replaces did not have is not taken, even when it
        # clears another one.
        contract = contracts.get(p.paragraph_id)
        broken = new_problems(
            paragraph_problems(p, contract, frame), paragraph_problems(new, contract, frame)
        )
        if broken:
            kept[p.paragraph_id] = broken[0]
            continue
        candidate = revised.replace_paragraph(new)
        if faults is not None:
            why = broken_form(faults(revised), candidate, faults)
            if why:
                kept[p.paragraph_id] = why
                continue
        diffs += semantic_diff(p, new)
        revised = candidate
    # The same for what only the whole section shows: a result printed twice.
    once_before = set(said_once_of(paper, section_id, frame))
    for problem in [x for x in said_once_of(revised, section_id, frame) if x not in once_before]:
        pid = problem.split(".s", 1)[0]
        old = section_paragraph(paper, section_id, pid)
        if old is not None and pid not in kept:
            kept[pid] = problem
            revised = revised.replace_paragraph(old)
    # And a sentence that says again what another one said.
    for problem in [x for x in repeats_of(revised, section_id, frame) if x not in repeats_before]:
        pid = problem.split(".s", 1)[0]
        old = section_paragraph(paper, section_id, pid)
        if old is not None and pid not in kept:
            kept[pid] = problem
            revised = revised.replace_paragraph(old)
    # A section the revision cut below the profile's length is kept as it was.
    after = revised.section(section_id)
    if long_enough and after is not None:
        short = section_length_problems(section_id, after.paragraphs, frame)
        if short:
            for p in section.paragraphs:
                kept.setdefault(p.paragraph_id, f"length: {short[0]}")
            revised = paper
            diffs = []
    responses = [
        r.model_copy(
            update={
                "outcome": "not_fixed",
                "note": f"the revision broke a rule and was not taken: {kept[pid]}",
            }
        )
        if (pid := _paragraph_of(issue_locator(issues, r.issue_id))) in kept
        else r
        for r in out.responses
    ]
    left += [
        f"{pid}: kept as it was; the revision broke a rule: {why}" for pid, why in kept.items()
    ]
    return revised, responses, diffs, left


class Ruling(BaseModel):
    ruling: Literal["refutes", "partial", "irrelevant"]
    quote: str = ""


def adjudicate_contests(
    ctx: RunContext, feedback: Feedback, frame: Frame, paper: Paper, ids: list[str]
) -> None:
    """The researcher's evidence against a scientific issue, weighed by an adjudicator who does
    not see the reviewer's verdict; an override is weighed too, so its record says what the
    evidence showed. The ruling is kept on the decision."""
    found = decisions.entries(feedback, ctx)
    backlog = {i["comment_id"]: i for i in ctx.read_json("review", ISSUES)["issues"]}
    texts = dict(paper.texts()) | {sid: s.text for sid, s in paper.sentences()}
    for e in found:
        if e["issue_id"] not in ids or not e.get("valid") or "ruling" in e:
            continue
        issue = backlog.get(e["issue_id"], {})
        ref = e.get("evidence_ref", "")
        text = texts.get(ref) or (frame.statements[ref].text if ref in frame.statements else "")
        span = e.get("support_span", "")
        if e["decision"] == "contest" and (not span or span.lower() not in text.lower()):
            e["ruling"] = "irrelevant"
            e["why"] = "the quoted words do not stand at the ref"
            continue
        if not span:
            e["ruling"] = "not adjudicated"
            continue
        ruling, _ = ask(
            ctx,
            f"contest-{e['issue_id']}",
            role="review",
            system=ADJUDICATE_REBUTTAL,
            task={
                "kind": "rebuttal",
                "issue": {k: issue.get(k, "") for k in ("locator", "quote", "issue")},
                "evidence": {"ref": ref, "span": span, "text": text},
                "response": e.get("reason", ""),
                "text": texts.get(issue.get("locator", ""), ""),
            },
            schema=Ruling,
            check=lambda o, _f: [],
        )
        e["ruling"] = ruling.ruling
    feedback.save(ctx, decisions.FILE, found)


def _unnumbered(problems: list[str]) -> Counter:
    """Problems counted without their sentence numbers, so one that only moved is not new."""
    return Counter(SENTENCE_NO.sub("", p) for p in problems)


def issue_locator(issues: list[dict], comment_id: str) -> str:
    return next((i["locator"] for i in issues if i["comment_id"] == comment_id), "")


def _paragraph_of(locator: str) -> str:
    return locator.split(".s", 1)[0]


def section_paragraph(paper: Paper, section_id: str, paragraph_id: str):
    section = paper.section(section_id)
    if section is None:
        return None
    return next((p for p in section.paragraphs if p.paragraph_id == paragraph_id), None)


def said_once_of(paper: Paper, section_id: str, frame: Frame) -> list[str]:
    section = paper.section(section_id)
    if section is None:
        return []
    return said_once_problems(
        section_id,
        [
            (f"{p.paragraph_id}.s{i}", s)
            for p in section.paragraphs
            for i, s in enumerate(p.sentences, start=1)
        ],
        frame,
    )


def repeats_of(paper: Paper, section_id: str, frame: Frame) -> list[str]:
    """Sentences of the section that say again what another sentence of the paper said, each
    named by the sentence of the pair that lies in the section."""
    section = paper.section(section_id)
    if section is None:
        return []
    here = {p.paragraph_id for p in section.paragraphs}
    out = []
    told = dict(paper.sentences())
    for i in craft.near_repeats([(sid, s.text, frame.trusted(s)) for sid, s in told.items()]):
        first = i.why.removeprefix("says again what ").split(" ", 1)[0]
        if restated_elsewhere(i, told[i.sentence_id], frame):
            continue
        if i.sentence_id.split(".s", 1)[0] in here:
            out.append(f"{i.sentence_id}: {i.why}")
        elif first.split(".s", 1)[0] in here:
            out.append(f"{first}: {i.sentence_id} says it again")
    return out


def snapshot(paper: Paper) -> str:
    return hashlib.sha256(
        json.dumps(paper.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    backlog = ctx.read_json("review", ISSUES)
    round_ = backlog["round"]
    paper = Paper.model_validate(ctx.read_json("review", PAPER_JSON))
    contracts = contracts_of(ctx)
    signoff = feedback.load(ctx, "signoff")
    researcher = bool(signoff and not signoff.get("consumed"))
    if researcher:
        # Sent back at sign-off: revise the signed-off draft for the researcher's findings only.
        last = feedback.load(ctx, "last")
        if last:
            paper, round_ = Paper.model_validate(last["paper"]), int(last["round"]) + 1
        issues = list(signoff["issues"])
        adjudicate_contests(ctx, feedback, frame, paper, signoff.get("contests", []))
        feedback.save(ctx, "signoff", {**signoff, "consumed": True})
    else:
        issues = [
            i
            for i in backlog["issues"]
            if not i["settled"] and i["severity"] in ("critical", "blocking", "major")
        ]
    requested = [i for i in issues if i["route"] == "experiment"]
    # What the editor kept open sits in the claims or the plan, or with a person: not the
    # revision's to patch.
    # Only what rewriting can fix reaches the revision: a fact the record lacks is the authors',
    # a template's wording the system's, and what the editor kept open sits in the claims or
    # the plan.
    issues = [i for i in issues if i["route"] == "revision"]
    tabs, figs = tables(frame.evidence), figure_titles(frame)
    faults = faults_of(ctx, frame)
    original = paper
    before_md = markdown(paper, frame.ledger, frame.sources, tabs, figs, polish=frame.polish)
    before_hash = snapshot(paper)
    responses: list[Response] = []
    diffs: list[dict] = []
    gaps = [
        f"needs a new analysis from the experiment run: {i['needs_analysis']} ({i['issue']})"
        for i in requested
    ]
    by_section: dict[str, list[dict]] = {}
    unplaced = []
    for i in issues:
        target = section_of(i["locator"], paper)
        if target:
            by_section.setdefault(target, []).append(i)
        else:
            unplaced.append(i)
    gaps += [
        f"not revised, it names no part of the paper: {i['issue']} (anchor it to a "
        "paragraph or sentence)"
        for i in unplaced
    ]
    # Data and Methods are written by code from the package: they change only when the package
    # does, so an issue there goes to the authors, never to a model rewrite.
    for section_id in CODE_SECTIONS:
        gaps += [
            f"for the authors, {i['locator']}: {i['issue']} (the {section_id} section is written "
            "from the package; it changes when the package does)"
            for i in by_section.pop(section_id, [])
        ]
    issues = [i for i in issues if i not in unplaced]
    for section_id, mine in by_section.items():
        ctx.checkpoint()
        if section_id == "front":
            keywords = paper.keywords

            stood = Counter(
                front_problems(
                    Front(title=paper.title, abstract=paper.abstract, keywords=keywords), frame
                )
            )

            def check(
                out: FrontRevision, final: bool, mine=mine, keywords=keywords, stood=stood
            ) -> list[str]:
                # Held to adding no fault, as the front is when it is taken.
                found = front_problems(
                    Front(title=out.title, abstract=out.abstract, keywords=keywords), frame
                )
                return list(Counter(found) - stood) + _responses(out.responses, mine)

            out, left = ask(
                ctx,
                f"revise-{round_}-front",
                role="stage",
                system=REVISE,
                task={
                    "kind": "revise_front",
                    "title": paper.title,
                    "abstract": paper.abstract,
                    "issues": mine,
                    "ledger": ledger_lines(frame.evidence),
                    "study": brief(frame.evidence, case_of(ctx)),
                    "abstract_words": list(frame.profile.abstract_words),
                },
                schema=FrontRevision,
                check=check,
            )
            title, abstract = neutralize(out.title, frame), neutralize(out.abstract, frame)
            if not any(i["locator"] == "title" for i in mine):
                title = paper.title  # no issue names the title: it stays as it was
            before = front_problems(
                Front(title=paper.title, abstract=paper.abstract, keywords=keywords), frame
            )
            after = new_problems(
                before,
                front_problems(Front(title=title, abstract=abstract, keywords=keywords), frame),
            )
            why = broken_form(
                faults(paper),
                paper.model_copy(update={"title": title, "abstract": abstract}),
                faults,
            )
            after = after or ([why] if why else [])
            if after:
                # The front as it was: the revision broke a rule it kept.
                left = [*left, f"front: kept as it was; the revision broke a rule: {after[0]}"]
                responses += [
                    r.model_copy(
                        update={
                            "outcome": "not_fixed",
                            "note": f"the revision broke a rule and was not taken: {after[0]}",
                        }
                    )
                    for r in out.responses
                ]
            else:
                paper = paper.model_copy(update={"title": title, "abstract": abstract})
                responses += out.responses
        else:
            # Each section's answers count, whoever wrote it: v142 dropped the answers of the
            # sections written free, and every finding on them read "No revised part answered it".
            if section_id in free_sections(paper):
                paper, given, changed, left = revise_free_section(
                    ctx, paper, section_id, mine, frame, round_, faults, rulings_of(ctx, feedback)
                )
            else:
                paper, given, changed, left = revise_section(
                    ctx, paper, section_id, mine, frame, contracts, round_, faults
                )
            responses += given
            diffs += changed
        gaps += [f"revision {section_id}: {p}" for p in left]
    paper = unify_scales(paper, frame)
    responses = checked(responses, issues, original, paper)
    after_md = markdown(paper, frame.ledger, frame.sources, tabs, figs, polish=frame.polish)
    items = []
    answered = {r.issue_id: r for r in responses}
    for i in issues:
        r = answered.get(i["comment_id"])
        if r and r.outcome == "fixed":
            items.append(RevisionItem(finding_id=i["comment_id"], outcome="fixed"))
        elif r and r.outcome in ("rebutted", "not_fixed", "needs_author"):
            items.append(
                RevisionItem(
                    finding_id=i["comment_id"],
                    outcome="not_fixed" if r.outcome == "needs_author" else r.outcome,
                    note=(r.note or "no reason given")
                    + (" (needs the authors)" if r.outcome == "needs_author" else ""),
                )
            )
        else:
            items.append(
                RevisionItem(
                    finding_id=i["comment_id"],
                    outcome="not_fixed",
                    note="No revised part answered it.",
                )
            )
    if issues:
        before_id = ctx.upload_blocking(BEFORE, SCHEMA, before_md)
        after_id = ctx.upload_blocking(AFTER, SCHEMA, after_md)
        patch = "".join(
            difflib.unified_diff(
                before_md.splitlines(keepends=True),
                after_md.splitlines(keepends=True),
                fromfile="before.md",
                tofile="after.md",
            )
        )
        ctx.publish_revision_blocking(round_, before_id, after_id, patch, items)
    log = (feedback.load(ctx, "changelog") or []) + [
        {
            "round": round_,
            "before": before_hash,
            "after": snapshot(paper),
            "issues": [
                {
                    "issue_id": i["comment_id"],
                    "reviewer": i["reviewer"],
                    "severity": i["severity"],
                    "locator": i["locator"],
                    "issue": i["issue"],
                    **(
                        {
                            "outcome": r.outcome,
                            "note": r.note,
                            "evidence_ref": r.evidence_ref,
                            "support_span": r.support_span,
                        }
                        if (r := answered.get(i["comment_id"]))
                        else {"outcome": "not_fixed", "note": "No revised part answered it."}
                    ),
                }
                for i in issues
            ],
            "requested_analyses": [
                {"issue_id": i["comment_id"], "analysis": i["needs_analysis"]} for i in requested
            ],
            "diff": diffs,
        }
    ]
    feedback.save(ctx, "changelog", log)
    # Reviewed again only when there was something to fix and the text moved: a round that
    # changed nothing would only find the same issues again.
    moved = snapshot(paper) != before_hash
    if issues and not moved and not researcher:
        gaps.append(f"no progress in round {round_}: no sentence changed")
    again = (
        not researcher
        and bool(issues)
        and moved
        and round_ < min(ctx.settings.review_rounds, ctx.limits.max_auto_revisions + 1)
        and ctx.passes_left("review") > 0
        and ctx.budget.remaining > ctx.settings.final_reserve_tokens
        and not out_of_time(ctx)
    )
    feedback.save(ctx, "last", {"paper": paper.model_dump(mode="json"), "round": round_})
    if again:
        feedback.save(ctx, "revised", {"paper": paper.model_dump(mode="json"), "round": round_})
    stage_event(
        ctx,
        "revised",
        {
            "round": round_,
            "issues": len(issues),
            "patched_sentences": len(diffs),
            "requested_analyses": len(requested),
            "again": again,
        },
        summary=f"Round {round_}: {len(diffs)} sentences patched for {len(issues)} issues"
        + ("; reviewing again" if again else ""),
    )
    printed, package, undrawn = unchecked_paper(ctx, frame, paper)
    gaps += undrawn
    return StepResult(
        outputs={
            DRAFT_2: after_md,
            PAPER: printed,
            PACKAGE_ZIP: package,
            CHANGE_LOG: {"rounds": log},
            RESPONSE_LETTER: response_letter(log),
            PAPER_JSON: paper.model_dump(mode="json"),
        },
        next="review" if again else None,
        gaps=gaps,
    )
