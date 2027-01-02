"""S16 Final Approval: the final checks, the statements a submission needs, the AI-use statement,
and the draft the researcher reads before signing. The shared gates decide whether the paper is
ready; until the researcher signs it is a draft that says so on its first line. The export step
after the sign gate writes the final package; the engine never submits it.

What only the authors know (funding, competing interests, contributions, an ethics approval) is
never invented: it stays a visible placeholder the checklist names."""

from __future__ import annotations

import datetime as dt
import re

from logos_engine import RunContext, StepResult

from logos_writing.argument_plan import ArgumentPlan, change_requests
from logos_writing.checkpoints import STATE, open_checkpoints
from logos_writing.compile import Compiled, compile_pdf
from logos_writing.craft import content_words
from logos_writing.decisions import apply as apply_decisions
from logos_writing.decisions import entries as decision_entries
from logos_writing.decisions import undecided as undecided_issues
from logos_writing.desk import STATE as DESK
from logos_writing.desk import held_back
from logos_writing.document import document_problems
from logos_writing.evidence import source_conflicts
from logos_writing.exhibits import appendix_figures, render_exhibit, tables
from logos_writing.feedback import Feedback
from logos_writing.free import with_rulings
from logos_writing.gates import GateResult, Signature, evaluate, look_alikes, open_blockers
from logos_writing.package import reporting, supplement
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Paper,
    Sentence,
    WrittenSection,
    met,
    unify_scales,
)
from logos_writing.readiness import Readiness, assess, open_issues, sheet
from logos_writing.render import bibtex, cited_keys, latex, markdown
from logos_writing.steps.bank_writing import declarations_asked
from logos_writing.steps.common import (
    ARGUMENT_PLAN,
    DISCLOSURE,
    FROZEN,
    ISSUES,
    MANUSCRIPT_TREE,
    OPEN_ISSUES,
    PAPER,
    PAPER_JSON,
    PDF,
    SHEET,
    VERIFICATION,
    VERIFIER,
    all_sources,
    ask,
    brief,
    case_of,
    conflicts_of,
    frame_of,
    glossary,
    latest_paper,
    locked_plans_of,
    package_of,
    planned_paragraphs,
    prior_keys,
    prior_rows,
    prior_summary,
    profile_of,
    record_sections,
    side_by_side,
    skeletons_of,
    stage_event,
    threat_checklist,
    tree_of,
)
from logos_writing.steps.draft import appendix_of, figure_titles
from logos_writing.steps.guard import faults_of
from logos_writing.steps.revision import rulings_of
from logos_writing.structure import definition_problems, structure_problems
from logos_writing.studies import several
from logos_writing.style import stems
from logos_writing.tokens import printed, token_keys
from logos_writing.verbalize import what_made
from logos_writing.verify import back_to_checked, name_every_exhibit, verify_paper

TO_COMPLETE = "[[To be completed by the authors: {}]]"


def _para(pid: str, text: str) -> DraftParagraph:
    return DraftParagraph(paragraph_id=pid, sentences=[Sentence(text=text, role="summary")])


def last_answer(approvals: list[dict], gate: str) -> dict | None:
    """The researcher's latest answer at ``gate`` (the claim lock or the sign-off), None when
    never asked."""
    return next((a for a in reversed(approvals) if a.get("gate") == gate), None)


def _day(answer: dict) -> str:
    at = answer.get("at")
    if not at:
        return "an unrecorded date"
    day = dt.datetime.fromisoformat(at)
    return f"{day.day} {day:%B %Y}"


def ai_statement(ctx: RunContext, approvals: list[dict]) -> str:
    """The AI-use statement, written from the approval ledger: the models that ran, and who
    decided at each gate. It never says a person approved what no person approved."""
    models = ctx.request.models
    lock, sign = last_answer(approvals, "G1"), last_answer(approvals, "G3")
    if lock is not None and lock.get("actor") == "user":
        locked = f"The researcher reviewed and locked the claims on {_day(lock)}."
    else:
        locked = (
            "No person reviewed the claims before drafting: the run was automatic, and the "
            "system took its recommended answer at each decision."
        )
    # What the signature approves is the wording, not that the draft is ready to submit: a draft
    # signed with items still open for the authors says so on its first page, and the statement
    # never calls a text final that the paper calls a draft.
    if sign is not None and sign.get("actor") == "user" and sign.get("action") == "approve":
        signed = f"The authors approved the wording of the text on {_day(sign)}."
    else:
        signed = "The authors have not yet approved the wording of the text."
    return (
        f"The manuscript was drafted by an AI writing system: a language model "
        f"({models.stage.model}) wrote the text from the study's experiment result package and "
        f"the authors' references, and a second model ({models.review.model}) reviewed it. Every "
        "number was printed by code from the package, every verdict is the one the study's record "
        "holds under its locked decision rule, and every reference was looked up in the indexes "
        "that hold it. The system did not collect or analyse data, run experiments, or choose the "
        f"conclusions the authors sign. {locked} {signed}"
    )


PLACEHOLDER = re.compile(r"\[\[To be completed by the authors: ([^\]]+)\]\]")


def body_placeholders(paper: Paper) -> list[str]:
    """What the body leaves to the authors (a tuning procedure the package does not hold)."""
    return list(
        dict.fromkeys(m[1] for _, text in paper.texts() for m in PLACEHOLDER.finditer(text))
    )


def data_line(d) -> str:
    """One data set as the availability statement names it: its name and version, its licence
    and its reference, each left to the authors when the record does not hold it (C01 printed
    "breast-cancer-wisconsin (None), None, cited as None")."""
    named = f"{d.name} ({d.version})" if d.version else d.name
    licence = d.license or TO_COMPLETE.format(f"the licence of {d.name}")
    cited = d.citation or TO_COMPLETE.format(f"the reference of {d.name}")
    return f"{named}, {licence}, cited as {cited}"


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


#: The declarations only the authors can give: heading, the name it is listed under, and the
#: bank's declaration type, whose step says what the declaration states.
AUTHORS_DECLARE = (
    ("Funding", "funding", "dc.funding"),
    ("Competing interests", "competing interests", "dc.competing-interests"),
    ("Author contributions", "author contributions", "dc.author-contributions"),
)


#: What only the authors know, as the request's parameters may carry it: each entry is the
#: authors' own statement, printed as they gave it.
AUTHORS_DECLARED = "authors_declared"
BYLINE, ETHICS = "byline", "ethics"


def declared_of(ctx: RunContext) -> dict[str, str]:
    """What the authors declared with the request (who they are, their funding, competing
    interests, contributions, ethics approval), each in their own words; empty without any. The
    system never writes these: what is not given stays a placeholder."""
    given = getattr(ctx, "params", None) or {}
    raw = given.get(AUTHORS_DECLARED) if isinstance(given, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {
        str(k).strip().lower(): " ".join(v.split())
        for k, v in raw.items()
        if isinstance(v, str) and v.strip()
    }


def back_matter(
    pkg, ai: str, asked: dict[str, str] | None = None, declared: dict[str, str] | None = None
) -> tuple[list[WrittenSection], list[str]]:
    """The statements after the body, and the placeholders the authors must fill. ``asked``:
    what the writing guide says each declaration states, by declaration type, so that a
    placeholder tells the authors what to give and not only its name. ``declared``: what the
    authors stated themselves (``declared_of``), printed in their words in place of a
    placeholder."""
    declared = declared or {}

    def to_give(name: str, kind: str) -> str:
        if declared.get(name):
            return declared[name]
        states = (asked or {}).get(kind, "").strip().rstrip(".")
        return TO_COMPLETE.format(f"{name} ({states[0].lower()}{states[1:]})" if states else name)

    data = "; ".join(data_line(d) for d in pkg.provenance.data)
    # The studies of one paper are rerun by the same commands, each on its own data: a command
    # and its code are named once.
    ran = list({(c.command, c.sha256): c for c in pkg.provenance.code}.values())
    code = "; ".join(
        dict.fromkeys(
            f"`{c.command}`" + (f" ({made})" if (made := what_made(c)) else f" ({c.entrypoint})")
            for c in ran
        )
    )
    # A lockfile or a runtime several environments share is named once.
    locks = list(dict.fromkeys(e.lockfile for e in pkg.provenance.environments))
    runtimes = list(dict.fromkeys(e.runtime for e in pkg.provenance.environments))
    packages = (
        f"The packages are pinned in {_and(locks)}, run under {_and(runtimes)}."
        if locks
        else TO_COMPLETE.format("the software the runs used, with its versions")
    )
    pinned = [f"the data {d.name} ({d.sha256[:12]}…)" for d in pkg.provenance.data]
    pinned += [f"the code of `{c.command}` ({c.sha256[:12]}…)" for c in ran]
    pinned += [
        f"the lockfile ({digest[:12]}…)"
        for digest in dict.fromkeys(e.lockfile_sha256 for e in pkg.provenance.environments)
    ]
    checksums = (
        "SHA-256 checksums identify " + "; ".join(pinned) + "; the full checksums are listed in "
        "the package's provenance record."
    )
    personal = any(d.personal_data for d in pkg.provenance.data)
    # A prediction about people answers TRIPOD+AI item 17 (ethics approval, consent or waiver)
    # whether or not its data are personal: the authors state it, the system never does.
    predictive = "TRIPOD+AI" in reporting.standards_for(pkg.protocol.specification)
    placeholders = [name for _, name, _ in AUTHORS_DECLARE if not declared.get(name)]
    if personal and not declared.get(ETHICS):
        placeholders.append("ethics approval or exemption for the personal data")
    elif predictive and not declared.get(ETHICS):
        placeholders.append("ethics approval, or why none was needed, for the data used")
    declarations = [
        _para(f"decl-{n}", f"{heading}: {to_give(name, kind)}")
        for n, (heading, name, kind) in enumerate(AUTHORS_DECLARE, start=1)
    ]
    if predictive and not personal:
        declarations.append(
            _para(
                "decl-4",
                "Ethics: "
                + (
                    declared.get(ETHICS)
                    or TO_COMPLETE.format(
                        "ethics approval and consent, or the waiver, or why none was needed for "
                        "the data used"
                    )
                ),
            )
        )
    if personal:
        declarations.append(
            _para(
                "decl-4",
                "Ethics: the data contain personal information. "
                + (
                    declared.get(ETHICS)
                    or TO_COMPLETE.format(
                        "ethics approval or exemption, and whether the people the data describe "
                        "were informed that their records could be used to rank risk"
                    )
                ),
            )
        )
    # open only where the record gives an address a reader can go to
    where = (
        f"The data are openly available: {data}."
        if all(re.match(r"https?://|doi:|10\.", d.uri or "") for d in pkg.provenance.data)
        else f"The study used {data}. "
        + TO_COMPLETE.format("where a reader can obtain the data, and under what licence")
    )
    sections = [
        WrittenSection(
            section_id="data_availability",
            heading="Data availability",
            # its own id: "data-1" is the first paragraph of the Data
            paragraphs=[_para("availability-1", where)],
        ),
        WrittenSection(
            section_id="code_availability",
            heading="Code availability",
            paragraphs=[
                _para(
                    "code-1",
                    f"The analysis {'of each study ' if several(pkg) else ''}is reproduced by "
                    f"{code}. {packages} "
                    f"{checksums}",
                )
            ],
        ),
        WrittenSection(section_id="ai_use", heading="Use of AI", paragraphs=[_para("ai-1", ai)]),
        WrittenSection(section_id="declarations", heading="Declarations", paragraphs=declarations),
    ]
    return sections, placeholders


def disclosure_of(ai: str, matter: list[WrittenSection]) -> str:
    return "\n".join(
        [
            "# AI-use statement and declarations (draft)",
            "",
            ai,
            "",
            *[f"- {p.text}" for p in matter[-1].paragraphs],
            "",
            "Edit this draft before submission. The system never submits the manuscript.",
            "",
        ]
    )


def contract_needs(ctx: RunContext) -> list[str]:
    """Facts a paragraph needs that the record lacks: the authors complete them."""
    if not ctx.exists("contracts", MANUSCRIPT_TREE):
        return []
    return [
        f"{p['paragraph_id']}: {need}"
        for p in planned_paragraphs(ctx)
        for need in p.get("needs", [])
    ]


ASKS_FOR = 0.6  # share of a placeholder's own words an issue must name to be about it
# Words any placeholder may share with an unrelated issue.
COMMON_WORDS = stems(
    "the each was were their its and for with from which data procedure step method details "
    "information value result paper model analysis"
)


def asks_for(need: str, issue: str) -> bool:
    """The issue names most of what the placeholder asks the authors for ("the data each
    preprocessing step was fitted on" against "leaves the preprocessing-fit data unspecified")."""
    words = _asked(need) - COMMON_WORDS
    return bool(words) and len(words & _asked(issue)) >= ASKS_FOR * len(words)


#: Words a reviewer and a placeholder use for the same request ("citations" for "the
#: publication or software reference").
SAME_ASK = {
    w: "cite" for w in ("citat", "cite", "cit", "referenc", "reference", "publicat", "source")
}


def _asked(text: str) -> set[str]:
    return {SAME_ASK.get(w, w) for w in stems(text)}


#: How a reviewer says a passage is a placeholder for the authors.
AUTHORS_TODO = re.compile(
    r"placeholder|to be completed|instruction to the authors|left to the authors|"
    r"for the authors to (complete|fill)|authors (must|need to|should) (complete|fill|supply)",
    re.I,
)


def latest_issues(ctx: RunContext, paper: Paper, decided: list[dict] = ()) -> list[dict]:
    """The issues of the last review, each marked ``revised`` when the text it points to changed
    after that review, with the researcher's decisions on them (``decided``): a researcher sees
    which blockers a revision may have closed."""
    if not ctx.exists("review", ISSUES):
        return []
    reviewed = Paper.model_validate(ctx.read_json("review", PAPER_JSON))
    before, after = dict(reviewed.texts()), dict(paper.texts())

    def text(texts: dict[str, str], locator: str) -> str | None:
        return texts.get(locator.split(".s")[0]) if locator else None

    def covered(issue: dict) -> bool:
        """An issue that only repeats a placeholder the authors already have on their list: it
        says so, or it names what a placeholder at that place asks for."""
        here = text(after, issue["locator"]) or ""
        said = issue["issue"].lower()
        if "[[" in here and AUTHORS_TODO.search(said):
            return True
        return any(asks_for(need, said) for need in PLACEHOLDER.findall(here))

    return apply_decisions(
        [
            {
                **i,
                "revised": text(before, i["locator"]) != text(after, i["locator"]),
                "covered": covered(i),
            }
            for i in ctx.read_json("review", ISSUES)["issues"]
        ],
        list(decided),
    )


def reporting_rows(ctx: RunContext, frame: Frame, paper: Paper) -> list:
    """The reporting checklists, filled from the paper with the statements after its body."""
    matter, _ = back_matter(package_of(ctx), "The use of AI is stated from the approvals.")
    return reporting.checklist(paper, frame, paper.back_matter or matter)


def paper_gates(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    placeholders: list[str],
    signature: Signature | None,
    verifier: dict | None,
    gate_state: dict | None = None,
    desk_state: dict | None = None,
    decided: list[dict] = (),
    approvers: tuple[int, int] = (1, 1),
    document: list[str] | None = None,
) -> list[GateResult]:
    """The shared gates of a paper, with everything the run knows of it; the editor reads the
    same list before the reviewers do. ``decided``: the researcher's decisions on the review's
    issues at sign-off."""
    issues = latest_issues(ctx, paper, decided)
    rows = reporting_rows(ctx, frame, paper)
    return evaluate(
        paper,
        frame,
        exhibits=[*figure_titles(frame), *tables(frame.evidence)],
        sources=all_sources(ctx),
        cards=frame.cards,
        placeholders=[*placeholders, *contract_needs(ctx), *reporting.authors_items(rows)],
        blockers=open_blockers(None, issues),
        signature=signature,
        core=record_sections(ctx, frame.evidence, frame.sources, frame.profile),
        verifier=verifier,
        skeletons=skeletons_of(ctx, frame),
        conflicts=[c["why"] for c in source_conflicts(frame.evidence.pkg)]
        + [b["issue"] for b in (desk_state or {}).get("blockers", []) if b["route"] == "author"],
        changes=[
            c["why"]
            for c in change_requests(
                ArgumentPlan.model_validate(ctx.read_json("evaluate", ARGUMENT_PLAN))
            )
        ],
        unapproved=open_checkpoints(gate_state or {}),
        structure=structure_problems(paper, frame, tree_of(ctx))
        + definition_problems(paper, frame, list(glossary(frame.evidence.pkg)["define"])),
        contradictions=[
            b["issue"] for b in (desk_state or {}).get("blockers", []) if b["route"] == "system"
        ],
        editor=held_back(desk_state),
        reporting=reporting.faults(rows),
        approvers=approvers,
        document=document,
        undecided=[
            f"{i['comment_id']} ({i['severity']}, {i.get('decision_class', 'other')})"
            for i in undecided_issues(issues, list(decided))
        ]
        if signature is not None and signature.signed
        else [],
    )


def check(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    placeholders: list[str],
    signature: Signature | None,
    verifier: dict | None,
    gate_state: dict | None = None,
    desk_state: dict | None = None,
    decided: list[dict] = (),
    approvers: tuple[int, int] = (1, 1),
    document: list[str] | None = None,
) -> tuple[Readiness, list[dict], dict]:
    """The gates, the readiness, the sentence sheet and ``verification.json`` of a paper."""
    sources = all_sources(ctx)
    gates = paper_gates(
        ctx,
        frame,
        paper,
        placeholders,
        signature,
        verifier,
        gate_state,
        desk_state,
        decided,
        approvers,
        document,
    )
    rows = sheet(paper, (verifier or {}).get("checks"))
    readiness = assess(gates, rows, (verifier or {}).get("fallback_rate"))
    by_key = {s.key: s for s in frame.sources}
    cited = [by_key[k] for k in cited_keys(paper) if k in by_key]
    quarantined = [s for s in sources if s.status != "verified"]
    traces = [p for g in gates if g.gate in ("values", "citations") for p in g.problems]
    body = "\n".join(t for _, t in paper.texts())
    values = [
        {
            "where": where,
            "key": key,
            "printed": printed(frame.ledger, key, form),
            "record": frame.ledger[key].source,
        }
        for where, text in paper.texts()
        for key, form in token_keys(text)
        if key in frame.ledger
    ]
    verification = {
        **readiness.as_json(),
        "passed": not traces,
        "passed_means": "traces only: every printed value and citation traces to the package or "
        "a verified source; it is not readiness (see status)",
        "problems": [p for g in gates if g.status == "failed" for p in g.problems],
        "checklist": [
            {"item": g.title, "ok": g.passed, "detail": "; ".join(g.problems) or g.note or "ok"}
            for g in gates
        ],
        "values": values,
        "verdicts": [j.as_json() for j in frame.evidence.judgements],
        "obligations": [
            {
                **o.as_json(),
                "met": met(o, body, frame.ledger, frame.code_printed) if o.requires else None,
            }
            for o in frame.evidence.obligations
        ],
        "citations": [{"key": s.key, "title": s.title, "doi": s.doi, "via": s.via} for s in cited],
        "not_cited": [
            {"citation": s.citation, "status": s.status, "reason": s.reason} for s in quarantined
        ],
        "look_alikes": look_alikes(cited, quarantined),
    }
    return readiness, rows, verification


def _figure_paths(frame: Frame, pkg) -> dict[str, str]:
    return {
        key: f"figures/{key.split(':', 1)[1]}.pdf"
        for key in [*figure_titles(frame), *(e.key for e in appendix_figures(pkg))]
    }


def printed_texts(
    ctx: RunContext, frame: Frame, pkg, paper: Paper, banner: str | None
) -> tuple[str, str, str, str]:
    """What the paper prints, without building it: the Markdown, the supplementary material,
    the LaTeX source with the supplement and without it."""
    titles = figure_titles(frame)
    tabs = tables(frame.evidence)
    appendix = appendix_of(frame)
    # A study the supplementary comparison names is listed in the references too.
    listed = prior_keys(ctx, frame)
    md = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tabs,
        titles,
        {k: f"figures/{k.split(':', 1)[1]}.png" for k in titles},
        banner=banner,
        polish=frame.polish,
        appendix=appendix,
        listed=listed,
    )
    paths = _figure_paths(frame, pkg)

    def source(supplement: str | None) -> str:
        return latex(
            paper,
            frame.ledger,
            tabs,
            titles,
            paths,
            profile_of(ctx),
            banner=banner,
            polish=frame.polish,
            sources=frame.sources,
            appendix=appendix,
            supplement=supplement,
            listed=listed,
        )

    supplied = supplement.supplementary(
        frame.evidence,
        prior_rows(ctx, frame),
        frame.aside,
        prior_summary(ctx, frame),
        locked_plans_of(ctx),
    )
    return md, supplied, source(supplied), source(None)


def supplement_tables(ctx: RunContext, frame: Frame) -> list[dict[str, str]]:
    """The tables of the paper's supplementary material, each by the name the text points to
    it by and what it holds, as the paper will print them."""
    supplied = supplement.supplementary(
        frame.evidence,
        prior_rows(ctx, frame),
        frame.aside,
        prior_summary(ctx, frame),
        locked_plans_of(ctx),
    )
    return [
        {"name": m[1], "holds": m[2]}
        for m in re.finditer(r"^## (Supplementary Table S\d+): (.+)$", supplied, re.M)
    ]


def render_files(
    ctx: RunContext, frame: Frame, pkg, paper: Paper, banner: str | None
) -> tuple[str, dict[str, bytes], Compiled]:
    """The Markdown, the files of the package and the compiled PDF, each opening with
    ``banner`` when the paper is a draft."""
    md, _, whole_tex, plain_tex = printed_texts(ctx, frame, pkg, paper, banner)
    files: dict[str, bytes] = {}
    for key, path in _figure_paths(frame, pkg).items():
        ctx.checkpoint()
        fid = key.split(":", 1)[1]
        files[path] = render_exhibit(pkg, key, "pdf", frame.language)
        files[f"figures/{fid}.png"] = render_exhibit(pkg, key, "png", frame.language)
    files["references.bib"] = bibtex(
        frame.sources, list(dict.fromkeys([*cited_keys(paper), *prior_keys(ctx, frame)]))
    ).encode()

    def compiled_from(tex: bytes) -> Compiled:
        return compile_pdf(
            {**{k: v for k, v in files.items() if not k.endswith(".png")}, "paper.tex": tex},
            timeout=ctx.settings.compile_timeout,
        )

    # The supplementary tables the text names are set after the references, so the one file a
    # reader is handed holds them. Should that source not compile, the paper is compiled without
    # them, as the package still holds them in a file of their own.
    whole = whole_tex.encode()
    compiled = compiled_from(whole)
    files["paper.tex"] = whole
    if compiled.pdf is None:
        plain = plain_tex.encode()
        again = compiled_from(plain)
        if again.pdf is not None:
            compiled, files["paper.tex"] = again, plain
    files["paper.md"] = md.encode()
    if compiled.pdf is not None:
        files["paper.pdf"] = compiled.pdf
    return md, files, compiled


#: The claims read back on the paper as it is signed.
FINAL_DELTA = "FinalGraphDelta.json"
#: In that file, the paragraphs whose revision did not stand, each with why.
UNDONE = "undone"


#: The share of a sentence's content words an earlier sentence holds when it said the same.
SAID_BEFORE = 0.8


def put_back(ctx: RunContext) -> list[str]:
    """The paragraphs the last final check put back to earlier words, each with why."""
    if not ctx.exists("signoff", FINAL_DELTA):
        return []
    return ctx.read_json("signoff", FINAL_DELTA).get(UNDONE) or []


def stood_before(text: str, before: DraftParagraph, whole: bool) -> bool:
    """Whether the paragraph said this sentence before it was revised: word for word (``whole``),
    or in most of its words."""
    if any(text == s.text for s in before.sentences):
        return True
    mine = content_words(text)
    return not whole and any(
        len(mine & content_words(s.text)) >= SAID_BEFORE * len(mine) for s in before.sentences
    )


#: The share of a qualifier's content words a paragraph holds when it carries the qualifier.
QUALIFIER_HELD = 0.5


def held_qualifier(qualifier: str, paragraph: DraftParagraph) -> bool:
    """Whether a paragraph carried a claim's qualifier, in these words or in others near them."""
    wanted = content_words(qualifier)
    return len(wanted & content_words(paragraph.text)) >= QUALIFIER_HELD * len(wanted)


def lost_in_revision(
    delta: dict, paper: Paper, before: Paper, qualifiers: dict[str, str] | None = None
) -> dict[str, list[str]]:
    """The paragraphs the revision changed whose read-back finds a locked claim without its
    qualifier or a claim no locked statement makes, with what was found; a paragraph the
    revision left as the review received it is not the revision's to undo, nor is a sentence the
    paragraph said before: going back would keep that sentence and lose the rest (I16: four
    paragraphs the researcher had asked to change went back for sentences they had always held).
    A claim was said before when its sentence or the claim itself was, in these words or in most
    of them (Results 4 of the same joint paper went back for a count its earlier sentence gave
    beside another fact, which the revision had moved to a sentence of its own); a qualifier
    counts as lost unless the sentence stands word for word, another sentence of the paragraph
    states the claim with it, or the paragraph never carried it (``qualifiers``): two paragraphs
    of the joint paper of 25 December 2026 went back, one whose next sentence gave the
    assumption and one that had never given it, and a request of the researcher went with each."""
    out: dict[str, list[str]] = {}
    qualified = {
        (str(c.get("sentence_id", "")).rsplit(".s", 1)[0], c.get("match"))
        for c in delta.get("matched", [])
        if c.get("caveat_present")
    }
    for kind in ("missing_caveat", "new"):
        for c in delta.get(kind, []):
            pid = str(c.get("sentence_id", "")).rsplit(".s", 1)[0]
            now, then = paper.paragraph(pid), before.paragraph(pid)
            if now is None or then is None or now.text == then.text:
                continue
            said = dict(paper.sentences()).get(str(c.get("sentence_id", "")))
            if said is not None and stood_before(said.text, then, whole=kind == "missing_caveat"):
                continue
            if kind == "new" and stood_before(str(c.get("claim", "")), then, whole=False):
                continue
            if kind == "missing_caveat":
                own = (qualifiers or {}).get(str(c.get("match")), "")
                if (pid, c.get("match")) in qualified or (own and not held_qualifier(own, then)):
                    continue
            what = (
                f"states {c.get('match')} without its qualifier"
                if kind == "missing_caveat"
                else f"claims “{c.get('claim')}”, which no locked claim says"
            )
            out.setdefault(pid, []).append(f"{c.get('sentence_id')} {what}")
    return out


def read_as_received(ctx: RunContext, frame, paper: Paper) -> dict | None:
    """The claims of the paper as it reaches sign-off, read while the verifier reads it: the
    reading holds for every section the verifier leaves as it was (``read_claims``)."""
    from logos_writing.steps.readback import read_claims, said_in

    if not ctx.exists("evaluate", FROZEN):
        return None
    claims, left = read_claims(ctx, frame, paper, "readback-final")
    return {
        "said": said_in(paper),
        "claims": [c.model_dump(mode="json") for c in claims],
        "left": left,
    }


def read_back_final(
    ctx: RunContext, frame, paper: Paper, before: Paper, ahead: dict | None = None
) -> tuple[Paper, dict, list[str]]:
    """The paper's claims read back as it is signed, and each paragraph the revision changed so
    that it lost a qualifier or gained a claim put back to the words the review received.
    ``ahead``: the reading made of the paper as it arrived (``read_as_received``)."""
    from logos_writing.steps.readback import qualifiers_of, read_back

    if not ctx.exists("evaluate", FROZEN):
        return paper, {}, []
    delta, _, _, _ = read_back(ctx, frame, paper, "readback-final", ahead)
    undone = []
    for pid, why in lost_in_revision(delta, paper, before, qualifiers_of(ctx, frame)).items():
        paper = paper.replace_paragraph(before.paragraph(pid))
        undone.append(f"{pid}: the revision was undone: {'; '.join(why)}")
    return paper, delta, undone


def checked_before(ctx: RunContext) -> dict | None:
    """The verifier's last report before this sign-off: the last sign-off's, else the draft's."""
    from logos_writing.steps.whole import CHECKED, WHOLE_READ_JSON

    if ctx.exists("signoff", VERIFIER):
        return ctx.read_json("signoff", VERIFIER)
    if ctx.exists("draft", WHOLE_READ_JSON):
        return ctx.read_json("draft", WHOLE_READ_JSON).get(CHECKED)
    return None


def paper_before(ctx: RunContext, feedback: Feedback) -> Paper | None:
    """The paper a paragraph of the last revision goes back to when the final check undoes it:
    what the researcher read at sign-off when they sent it back, which an earlier final check
    had let stand, else the paper as the review received it. The third pass of the joint paper
    of 26 December 2026 put a paragraph nobody had asked to change back to its words before the
    review, and lost what the review and two passes had mended there."""
    from logos_writing.steps.revision import SIGNED

    signed = (feedback.load(ctx, "last") or {}).get(SIGNED)
    if signed:
        return Paper.model_validate(signed)
    received = [x for x in ("journal_fit", "readback") if ctx.exists(x, PAPER_JSON)]
    return latest_paper(ctx, *received) if received else None


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    pkg = package_of(ctx)
    # A paper the editor held back skips review and revision: it reaches sign-off as it was.
    paper = latest_paper(ctx, "revision", "review")
    ai = ai_statement(ctx, feedback.load(ctx, "approvals") or [])
    matter, placeholders = back_matter(pkg, ai, declarations_asked(ctx), declared_of(ctx))
    paper = paper.model_copy(
        update={
            "back_matter": matter,
            "byline": declared_of(ctx).get(BYLINE, ""),
            "sections": name_every_exhibit(paper.sections, frame),
        }
    )
    placeholders = body_placeholders(paper) + placeholders
    # A sentence the checker refused, kept for the researcher, stands on the researcher's ruling
    # in those words: recorded as ruled, never as passed.
    paper = with_rulings(paper, rulings_of(ctx, feedback), frame)
    faults = faults_of(ctx, frame)
    case = brief(frame.evidence, case_of(ctx))["case"]
    # What the check before this one let stand, in the same words against the same record, is
    # not asked again: the one of the last sign-off, when the researcher sent the paper back,
    # else the one the draft ended on; then the one just made.
    earlier = checked_before(ctx)
    arrived = unify_scales(paper, frame)
    before = paper_before(ctx, feedback)
    # The verifier and the read-back read the same paper and never each other's answer: at once.
    # A section the verifier then changes is read back again (``read_claims``).
    (paper, report), *read = side_by_side(
        ctx,
        [
            lambda: verify_paper(
                ctx, frame, arrived, ask, case=case, faults=faults, earlier=earlier
            ),
            *([lambda: read_as_received(ctx, frame, arrived)] if before is not None else []),
        ],
    )
    # A paragraph a revision left with a sentence that does not follow goes back to its checked
    # words, and the paper as it then stands is checked again.
    undone: list[str] = []
    if before is not None:
        paper, undone = back_to_checked(paper, before, report, faults)
        if undone:
            paper, report = verify_paper(
                ctx,
                frame,
                unify_scales(paper, frame),
                ask,
                case=case,
                faults=faults,
                earlier=report.as_json(),
                just_checked=True,
            )
    # The claims read back once more on the paper as it is signed: a paragraph the revision
    # changed so that it drops a locked claim's qualifier or makes a claim no locked statement
    # makes goes back to the words before that revision (v142's caveats were read back only
    # before the review).
    final_delta: dict = {}
    if before is not None:
        paper, final_delta, reverted = read_back_final(ctx, frame, paper, before, read[0])
        undone += reverted
        if reverted:
            paper, report = verify_paper(
                ctx,
                frame,
                unify_scales(paper, frame),
                ask,
                case=case,
                faults=faults,
                earlier=report.as_json(),
                just_checked=True,
            )
    if undone:  # told at the signature: what was asked for there is not in the paper
        final_delta = {**final_delta, UNDONE: undone}
    paper = unify_scales(paper, frame)  # a rewrite of the verifier keeps its marks, not their scale
    verifier = report.as_json()
    # The printed document read whole, one part against another, before it is handed over.
    md, supplied, tex, _ = printed_texts(ctx, frame, pkg, paper, None)
    document = document_problems(frame, md, supplied, tex)
    readiness, rows, verification = check(
        ctx,
        frame,
        paper,
        placeholders,
        None,
        verifier,
        feedback.load(ctx, STATE),
        feedback.load(ctx, DESK),
        decision_entries(feedback, ctx),
        document=document,
    )
    md, _, compiled = render_files(ctx, frame, pkg, paper, readiness.banner)
    outputs: dict = {
        PAPER: md,
        VERIFICATION: verification,
        DISCLOSURE: disclosure_of(ai, matter),
        PAPER_JSON: paper.model_dump(mode="json"),
        OPEN_ISSUES: open_issues(
            readiness, frame.candidates, conflicts_of(ctx), threats=threat_checklist(ctx)
        ),
        SHEET: {"rows": rows},
        VERIFIER: verifier,
        **({FINAL_DELTA: final_delta} if final_delta else {}),
    }
    gaps = [f"final check: {p}" for p in verification["problems"]] + undone
    gaps.append("declarations to complete before submission: " + ", ".join(placeholders))
    if compiled.pdf is not None:
        outputs[PDF] = compiled.pdf
    else:
        gaps.append("the PDF was not built: " + "; ".join(compiled.errors))
    stage_event(
        ctx,
        "signoff_ready",
        {
            "passed": verification["passed"],
            "status": readiness.status,
            "open_items": len(readiness.reasons),
            "pdf": compiled.pdf is not None,
            "values": len(verification["values"]),
            "citations": len(verification["citations"]),
            "to_complete": placeholders,
        },
        summary=f"Final check: {readiness.status}, {len(readiness.reasons)} open items; "
        + ("PDF built" if compiled.pdf else "PDF not built"),
    )
    return StepResult(outputs=outputs, gaps=gaps)
