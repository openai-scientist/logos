"""S11 Section Drafting: each section the model writes is a step of its own, in the order the
paper is written (Results, Discussion, Limitations, Introduction, Conclusion), each writer locked
to its section's contracts, sharing one glossary and reading what the sections before it said.
The researcher chooses how strongly the findings are worded before the Discussion, and keeps each
section as written or another writing of it. The title and abstract come last, from the finished
text. A blocked paragraph is never written."""

from __future__ import annotations

import re

from logos_engine import AskOption, RunContext, StepError, StepResult

from logos_writing import checkpoints, craft
from logos_writing.checkpoints import Option, Scorecard, rows_from, run_checkpoint
from logos_writing.desk import editor_comments, kept_section
from logos_writing.exhibits import (
    appendix_figures,
    exhibit_caption,
    figure_keys,
    render_exhibit,
    tables,
)
from logos_writing.feedback import Feedback
from logos_writing.moves import recipes_for
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Front,
    Paper,
    ParagraphContract,
    SectionDraft,
    Sentence,
    WrittenSection,
    abstract_gap_problems,
    draft_problems,
    front_problems,
    section_length_problems,
    unify_scales,
    with_placeholder,
)
from logos_writing.prompts import FRONT, SECTION
from logos_writing.render import markdown
from logos_writing.steps.common import (
    BLUEPRINT,
    DECISIONS,
    DRAFT_1,
    PACKAGE_ZIP,
    PAPER,
    PAPER_JSON,
    PROVENANCE,
    STORY_PLAN,
    UNCHECKED,
    WORDING,
    ask,
    brief,
    case_of,
    frame_of,
    glossary,
    headings,
    ledger_lines,
    planned_paragraphs,
    sources_brief,
    stage_event,
    statements_brief,
    tree_of,
    zip_files,
)
from logos_writing.story import StoryPlan, story_brief
from logos_writing.structure import point_problems
from logos_writing.style import ORDER, TYPED_LABEL, VERB_OF, split_sentences
from logos_writing.synthesis import brief as synthesis_brief
from logos_writing.tokens import CITE, TOKEN, UNRESOLVED, cite_keys, token_keys
from logos_writing.verbalize import code_sections
from logos_writing.verify import name_every_exhibit, verify_paper


def neutralize(text: str, frame: Frame) -> str:
    """Marks that point nowhere, left after the last try, become visible placeholders; citations
    of unverified sources are dropped. Both stay problems until a later step fixes them."""

    def value(m: re.Match[str]) -> str:
        key = m[1]
        return m[0] if key in frame.ledger or key in frame.labels else UNRESOLVED.format(key)

    def cite(m: re.Match[str]) -> str:
        keys = [k.strip().lstrip("@") for k in m[1].split(";")]
        kept = [k for k in keys if k in frame.keys]
        return f"[@{'; @'.join(kept)}]" if kept else ""

    # The word a figure or table mark prints itself, typed before it, goes: it reads twice.
    return TYPED_LABEL.sub("", CITE.sub(cite, TOKEN.sub(value, text)))


def clean(
    d: SectionDraft, contracts: list[ParagraphContract], frame: Frame
) -> list[DraftParagraph]:
    by_id = {p.paragraph_id: p for p in d.paragraphs}
    return [
        with_placeholder(
            DraftParagraph(
                paragraph_id=c.paragraph_id,
                sentences=[
                    s.model_copy(
                        update={
                            "text": neutralize(s.text, frame),
                            "statements": [x for x in s.statements if x in frame.statements],
                            "origin": "model",
                        }
                    )
                    for s in by_id[c.paragraph_id].sentences
                ],
            ),
            frame,
        )
        for c in contracts
        if c.paragraph_id in by_id
    ]


def wording_table(frame: Frame) -> list[dict]:
    return [
        {
            "statement_id": sid,
            "type": frame.statements[sid].type,
            "verb": VERB_OF[strength],
            "strength": strength,
            "status": frame.statements[sid].status,
        }
        for sid, strength in frame.strength.items()
        if sid in frame.statements
    ]


def weaker(strength: str) -> str:
    order = ["none", "suggest", "indicate", "show"]
    return order[max(0, ORDER[strength] - 1)] if strength != "none" else "none"


def provenance(paper: Paper) -> list[dict]:
    return [
        {
            "sentence_id": sid,
            "role": s.role,
            "statements": s.statements,
            "keys": [k for k, _ in token_keys(s.text) if not k.startswith(("fig:", "tab:"))],
            "exhibits": [k for k, _ in token_keys(s.text) if k.startswith(("fig:", "tab:"))],
            "cites": cite_keys(s.text),
        }
        for sid, s in paper.sentences()
    ]


def write_section(
    ctx: RunContext,
    section_id: str,
    contracts: list[ParagraphContract],
    frame: Frame,
    common: dict,
    name: str,
    *,
    strategy: str = "",
    note: str | None = None,
) -> tuple[WrittenSection, list[str]]:
    """One section from its contracts. ``strategy``: how this writing differs from the first;
    ``note``: the researcher's note on the writing they saw."""
    spec = frame.profile.section(section_id)
    assert spec is not None
    system = SECTION.replace("{guidance}", spec.guidance).replace("{tense}", spec.tense)
    carried = {x for c in contracts for x in c.statements}
    cited = {k for c in contracts for k in c.cites}

    def check(d: SectionDraft, final: bool) -> list[str]:
        return draft_problems(d, contracts, frame) + [
            f"length: {p}" for p in section_length_problems(section_id, d.paragraphs, frame)
        ]

    notes = [*common.get("researcher_comments", []), *([note] if note else [])]
    draft, left = ask(
        ctx,
        name,
        role="stage",
        system=system,
        task={
            "kind": "section",
            "section": {
                "section_id": section_id,
                "heading": spec.heading,
                "words": list(spec.words),
                "moves": spec.moves,
            },
            "contracts": [c.model_dump(mode="json") for c in contracts],
            "recipes": recipes_for(section_id, [m for c in contracts for m in c.moves]),
            "statements": statements_brief(
                {k: v for k, v in frame.statements.items() if k in carried}
            ),
            "obligations": [
                frame.obligations[o].as_json()
                for c in contracts
                for o in c.obligations
                if o in frame.obligations
            ],
            "sources": sources_brief([s for s in frame.sources if s.key in cited]),
            **(
                {"synthesis": synthesis_brief(frame.synthesis, frame.atoms, frame.card_keys)}
                if frame.synthesis and section_id == "discussion"
                else {}
            ),
            **{k: v for k, v in common.items() if k != "researcher_comments"},
            **({"strategy": strategy} if strategy else {}),
            **({"researcher_comments": notes} if notes else {}),
        },
        schema=SectionDraft,
        check=check,
    )
    return (
        WrittenSection(
            section_id=section_id, heading=spec.heading, paragraphs=clean(draft, contracts, frame)
        ),
        left,
    )


#: The sections the model writes, each in a step of its own, in the order they are written:
#: what the paper found first, the front last. Related work, when the profile has it, is
#: written after the Introduction it extends.
SECTION_ORDER = (
    "results",
    "discussion",
    "limitations",
    "introduction",
    "related_work",
    "conclusion",
)
SECTION_JSON = "Section.json"
#: Other ways to write a section (Schimel, Writing Science, chs. 12-13), each one strategy.
SECTION_STRATEGIES = (
    (
        "old before new",
        "Open each sentence on what the reader has already met and end it on what is new.",
    ),
    (
        "each sentence picks up the last",
        "Let each sentence open on the word the sentence before it ended on, so the thread "
        "of each paragraph runs unbroken.",
    ),
)
TITLE_STRATEGY = (
    "a title that states the result",
    "Make the title a statement of the main result, in the key terms, with no value.",
)


def step_of(section_id: str) -> str:
    return f"draft_{section_id}"


def common_context(ctx: RunContext, frame: Frame) -> dict:
    """What every writer of the paper reads besides its own contracts."""
    outline = ctx.read_json("outline", BLUEPRINT)
    return {
        "study": brief(frame.evidence, case_of(ctx)),
        "ledger": ledger_lines(frame.evidence),
        "glossary": glossary(frame.evidence.pkg)["terms"],
        "contributions": outline["contributions"],
        "wording": wording_table(frame),
        "story": story_brief(
            StoryPlan.model_validate(ctx.read_json("outline", STORY_PLAN)), frame.statements
        ),
    }


def written_of(ctx: RunContext, section_id: str) -> WrittenSection | None:
    if section_id not in SECTION_ORDER:
        return None
    step = step_of(section_id)
    if not ctx.exists(step, SECTION_JSON):
        return None
    body = ctx.read_json(step, SECTION_JSON)
    return WrittenSection.model_validate(body) if body.get("paragraphs") else None


def wording_of(ctx: RunContext, frame: Frame) -> None:
    """The wording the researcher chose before the Discussion, for every section after it."""
    step = step_of("discussion")
    if ctx.exists(step, WORDING):
        frame.strength = dict(ctx.read_json(step, WORDING)["strength"])


def _kept(before: WrittenSection, after: WrittenSection) -> float:
    a = {w.lower() for p in before.paragraphs for w in p.text.split()}
    b = {w.lower() for p in after.paragraphs for w in p.text.split()}
    return round(len(a & b) / len(a | b), 3) if a | b else 1.0


def verified(ctx: RunContext, frame: Frame, paper: Paper) -> int:
    """How many of the paper's model sentences the verifier finds do not follow."""
    case = brief(frame.evidence, case_of(ctx))["case"]
    _, report = verify_paper(ctx, frame, paper, ask, case=case, rewrite=False)
    return report.fallback


def section_card(
    key: str, section: WrittenSection, frame: Frame, left: list[str], tree
) -> Scorecard:
    """A written section against the rules: hard ones for each sentence, the plan and where each
    paragraph's point stands; the revision's for its craft."""
    sentences = [
        p
        for para in section.paragraphs
        for n, x in enumerate(para.sentences, start=1)
        for p in frame.sentence_problems(f"{para.paragraph_id}.s{n}", x)
    ]
    paper = Paper(title="", abstract="", keywords=[], sections=[section])
    rows = rows_from(sentences, "sentence-rules", "H")
    rows += rows_from(left, "plan", "H")
    rows += rows_from(point_problems(paper, tree) if tree else [], "points", "H")
    craft_issues = [
        f"{i.sentence_id}: {i.why}"
        for para in section.paragraphs
        for n, x in enumerate(para.sentences, start=1)
        if not frame.trusted(x)
        for i in craft.sentence_issues(
            f"{para.paragraph_id}.s{n}",
            x.text,
            section.section_id,
            cites_per_bracket=frame.profile.cites_per_bracket,
        )
    ]
    rows += rows_from(craft_issues, "sentence-craft", "M", "Schimel, Writing Science, chs. 12-16")
    flow = [
        f"{i.sentence_id}: {i.why}"
        for para in section.paragraphs
        for i in craft.paragraph_issues(
            para.paragraph_id,
            [(f"{para.paragraph_id}.s{n}", x.text) for n, x in enumerate(para.sentences, 1)],
            section.section_id,
            frame.key_terms,
            limits=frame.limits,
        )
    ]
    rows += rows_from(flow, "flow", "M", "Schimel, Writing Science, ch. 13")
    return Scorecard(checkpoint=key, rows=rows)


def section_run(ctx: RunContext, feedback: Feedback, section_id: str) -> StepResult:
    """Write one section, and let the researcher keep it or take another writing of it."""
    waiting = checkpoints.unapproved_plan(ctx, feedback)
    if waiting:
        raise StepError(
            "CHECKPOINT_UNAPPROVED",
            "a section is written only from an approved plan; not approved: "
            + ", ".join(waiting)
            + ". Reopen and approve it, and the draft is written from it.",
        )
    kept = kept_section(feedback, ctx, section_id)
    if kept is not None:
        # The editor sent the paper back for other sections: this one stands as it was.
        body, wording = kept
        stage_event(
            ctx,
            "section_written",
            {"section_id": section_id, "paragraphs": len(body["paragraphs"]), "option": "kept"},
            summary=f"Kept {body.get('heading') or section_id} as it was: the editor did not "
            "name it",
        )
        return StepResult(
            outputs={
                SECTION_JSON: body,
                **({WORDING: wording} if section_id == "discussion" and wording else {}),
            }
        )
    frame = frame_of(ctx)
    decisions = []
    outputs: dict = {}
    if section_id == "discussion":
        ceiling_verb = VERB_OF[max(frame.strength.values(), key=ORDER.__getitem__, default="none")]
        answer = ctx.ask(
            "How strongly should the findings be worded?",
            [
                AskOption(
                    id="allowed",
                    label=f"As strongly as the evidence allows: at most “{ceiling_verb}”",
                ),
                AskOption(id="weaker", label="One step weaker throughout"),
            ],
            "allowed",
            "The Discussion is written with this wording, and the read-back holds the text to it; "
            "the claim ceiling and the debate set the strongest wording each claim may take.",
            action="claim_wording",
        )
        if answer.option_id == "weaker":
            frame.strength = {k: weaker(v) for k, v in frame.strength.items()}
        outputs[WORDING] = {"choice": answer.option_id, "strength": frame.strength}
        decisions.append({"stop": "G2", "answer": answer.option_id, "by": answer.by})
    else:
        wording_of(ctx, frame)
    contracts = [
        ParagraphContract.model_validate(p)
        for p in planned_paragraphs(ctx)
        if p["section_id"] == section_id and p["status"] == "ok"
    ]
    if not contracts:
        return StepResult(
            outputs={SECTION_JSON: {"section_id": section_id, "paragraphs": []}, **outputs}
        )
    common = common_context(ctx, frame)
    common["earlier"] = {
        sid: [p.text for p in w.paragraphs]
        for sid in SECTION_ORDER[: SECTION_ORDER.index(section_id)]
        if (w := written_of(ctx, sid)) is not None
    }
    common["researcher_comments"] = feedback.load(ctx, "sentence_notes") or []
    if comments := editor_comments(feedback, ctx, section_id):
        common["editor_comments"] = comments
    tree = tree_of(ctx)
    key = f"S:{section_id}"
    spec = frame.profile.section(section_id)
    heading = spec.heading
    node = next((s for s in tree.sections if s.template == section_id), None) if tree else None
    # The term each paragraph uses and the one it opens on, as the plan placed them.
    common["threads"] = {
        p.paragraph_id: {
            "key_term": p.key_term,
            "link_in": p.link_in,
            **({"group_term": p.group_term} if p.group_term else {}),
        }
        for p in (node.paragraphs if node else [])
        if p.key_term or p.link_in or p.group_term
    }
    stage_event(
        ctx,
        "section_brief",
        {
            "section_id": section_id,
            "purpose": spec.guidance,
            "moves": [
                {"move": m, "pattern": p.pattern, "paragraph": p.paragraph_id}
                for p in (node.paragraphs if node else [])
                for m in p.moves[:1]
            ],
            "tense": spec.tense,
            "key_terms": frame.key_terms,
            "earlier": list(common["earlier"]),
        },
        summary=f"Writing the {heading}",
    )

    def options(note: str | None):
        out = []
        built, left = write_section(
            ctx,
            section_id,
            contracts,
            frame,
            common,
            f"section-{section_id}" if note is None else f"section-{section_id}-note",
            note=note,
        )
        versions = [
            (
                "built",
                f"The {heading} as written",
                "as planned" if note is None else "with your note",
                built,
                left,
            )
        ]
        for n, (name, steer) in enumerate(SECTION_STRATEGIES, start=1):
            alt, alt_left = write_section(
                ctx,
                section_id,
                contracts,
                frame,
                common,
                f"section-{section_id}-option-{n}",
                strategy=steer,
            )
            versions.append(
                (chr(ord("A") + n - 1), f"The {heading} written with {name}", name, alt, alt_left)
            )
        out = []
        for option_id, label, strategy, section, gaps in versions:
            card = section_card(key, section, frame, gaps, tree)
            # Every way shown went through the verifier, as the paper itself will.
            dropped = verified(
                ctx, frame, Paper(title="", abstract="", keywords=[], sections=[section])
            )
            out.append(
                (
                    Option(
                        option_id=option_id,
                        label=label,
                        strategy=strategy,
                        scorecard=card,
                        dropped=dropped,
                        kept=_kept(built, section),
                        changed=[]
                        if option_id == "built"
                        else [p.paragraph_id for p in section.paragraphs],
                    ),
                    (section, gaps),
                )
            )
        return out, {SECTION_JSON: ("writing.section/v1", built.model_dump(mode="json"))}

    (section, left), decision = run_checkpoint(
        ctx,
        feedback,
        key,
        f"Which writing of the {heading} should the paper keep?",
        options,
        ask_researcher=ctx.settings.review_depth == "full",
        stop_on_hard=False,
    )
    decisions.append(
        {
            "stop": key,
            "answer": decision.option_id,
            "by": decision.by,
            "approved": decision.approved,
        }
    )
    stage_event(
        ctx,
        "section_checked",
        {"section_id": section_id, "scorecard": decision.scorecard},
        summary=f"Checked the {heading}",
    )
    stage_event(
        ctx,
        "section_written",
        {
            "section_id": section_id,
            "paragraphs": len(section.paragraphs),
            "option": decision.option_id,
        },
        summary=f"Wrote {section.heading}",
    )
    return StepResult(
        outputs={
            SECTION_JSON: section.model_dump(mode="json"),
            DECISIONS: {"decisions": decisions},
            **outputs,
            **checkpoints.outputs(ctx, feedback, [decision]),
        },
        gaps=[f"{section_id}: {p}" for p in left],
    )


def front_card(front: Front, frame: Frame, left: list[str]) -> Scorecard:
    rows = rows_from(front_problems(front, frame, final=True), "front-rules", "H")
    rows += rows_from(left, "front-plan", "H")
    rows += rows_from(abstract_gap_problems(front, frame), "abstract-gap", "M")
    first = split_sentences(front.abstract)[:1]
    rows += rows_from(
        [i.why for s in first for i in craft.opening_issues("abstract.s1", s, frame.brief)],
        "opening",
        "M",
        "The Craft of Research, 16.7",
    )
    rows += rows_from(
        [
            f"title: {i.why}"
            for i in craft.class_label_issues("title", front.title, frame.class_labels)
        ],
        "people-first",
        "M",
    )
    return Scorecard(checkpoint="S:front", rows=rows)


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    """The paper from its sections: code's Data and Methods, each section the researcher kept,
    every exhibit named, then the title and abstract from the finished text."""
    frame = frame_of(ctx)
    wording_of(ctx, frame)
    outline = ctx.read_json("outline", BLUEPRINT)
    order = [s["section_id"] for s in outline["sections"]]
    # Data and Methods are what the package states: code writes them, no model call.
    written: dict[str, WrittenSection] = {
        sid: section
        for sid, section in code_sections(
            frame.evidence, frame.sources, headings(frame.profile)
        ).items()
        if sid in order
    }
    for sid in order:
        if sid not in written and (w := written_of(ctx, sid)) is not None:
            written[sid] = w
    sections = name_every_exhibit([written[s] for s in order if s in written], frame)
    body = [
        {"section_id": s.section_id, "paragraphs": [p.text for p in s.paragraphs]} for s in sections
    ]
    condition = frame.story.condition if frame.story else None
    gap = frame.statements.get(condition) if condition else None
    common = common_context(ctx, frame)
    front_notes = [
        c for c in editor_comments(feedback, ctx) if " at title" in c or " at abstract" in c
    ]

    def write_front(name: str, strategy: str = "", note: str | None = None):
        return ask(
            ctx,
            name,
            role="stage",
            system=FRONT,
            task={
                "kind": "front",
                "working_title": outline["working_title"],
                "predictive": frame.evidence.pkg.protocol.specification.claim_kind == "predictive",
                "key_terms": frame.key_terms,
                "gap": gap.text if gap else "",
                "abstract_words": list(frame.profile.abstract_words),
                "body": body,
                "ledger": common["ledger"],
                "wording": common["wording"],
                "glossary": common["glossary"],
                **({"strategy": strategy} if strategy else {}),
                **({"researcher_comments": [note]} if note else {}),
                **({"editor_comments": front_notes} if front_notes else {}),
            },
            schema=Front,
            check=lambda f, final: front_problems(f, frame, final=final),
        )

    def options(note: str | None):
        built, left = write_front("front" if note is None else "front-note", note=note)
        name, steer = TITLE_STRATEGY
        alt, alt_left = write_front("front-option-1", strategy=steer)
        out = []
        for option_id, label, strategy, front, gaps in (
            (
                "built",
                "The title and abstract as written",
                "as planned" if note is None else "with your note",
                built,
                left,
            ),
            ("A", f"The title and abstract with {name}", name, alt, alt_left),
        ):
            paper = Paper(
                title=neutralize(front.title, frame),
                abstract=neutralize(front.abstract, frame),
                keywords=front.keywords,
                sections=[],
            )
            out.append(
                (
                    Option(
                        option_id=option_id,
                        label=label,
                        strategy=strategy,
                        scorecard=front_card(front, frame, gaps),
                        dropped=verified(ctx, frame, paper),
                        kept=1.0 if option_id == "built" else 0.0,
                        changed=[] if option_id == "built" else ["title", "abstract"],
                    ),
                    (front, gaps),
                )
            )
        return out, {}

    (front, left), decision = run_checkpoint(
        ctx,
        feedback,
        "S:front",
        "Which title and abstract should the paper keep?",
        options,
        ask_researcher=ctx.settings.review_depth == "full",
        stop_on_hard=False,
    )
    gaps = [f"front: {p}" for p in left]
    paper = Paper(
        title=neutralize(front.title, frame),
        abstract=neutralize(front.abstract, frame),
        keywords=front.keywords,
        sections=sections,
    )
    paper = unify_scales(paper, frame)
    md = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        polish=frame.polish,
    )
    unchecked, package, undrawn = unchecked_paper(ctx, frame, paper)
    gaps += undrawn
    return StepResult(
        outputs={
            DRAFT_1: md,
            # What the run publishes if it stops before the final checks (a token cap): never
            # ready, and with its figures.
            PAPER: unchecked,
            PACKAGE_ZIP: package,
            PROVENANCE: {"sentences": provenance(paper)},
            PAPER_JSON: paper.model_dump(mode="json"),
            DECISIONS: {
                "decisions": [
                    {
                        "stop": decision.checkpoint,
                        "answer": decision.option_id,
                        "by": decision.by,
                        "approved": decision.approved,
                    }
                ]
            },
            **checkpoints.outputs(ctx, feedback, [decision]),
        },
        gaps=gaps,
    )


def figure_titles(frame: Frame) -> dict[str, str]:
    """Each figure's caption, which reads apart from the text."""
    return {
        key: exhibit_caption(frame.evidence.pkg, key, frame.language)
        for key in figure_keys(frame.evidence.pkg)
        if key in frame.labels
    }


def appendix_of(frame: Frame) -> list[tuple[str, str, str]]:
    """The figures the paper does not argue from, which code lists after the text: each as its
    label ("Figure A1"), its caption and the file of its image."""
    pkg = frame.evidence.pkg
    return [
        (
            f"Figure A{n}",
            exhibit_caption(pkg, e.key, frame.language),
            f"figures/{e.key.split(':', 1)[1]}.png",
        )
        for n, e in enumerate(appendix_figures(pkg), 1)
    ]


def unchecked_paper(ctx: RunContext, frame: Frame, paper: Paper) -> tuple[str, bytes, list[str]]:
    """The paper a run publishes when it stops before its final checks: the Markdown under the
    unchecked banner, and a package of it with each figure drawn by code from the result package
    (no model call), the same images the final package carries. The last item lists the figures
    that could not be drawn; the paper shows their captions alone."""
    titles = figure_titles(frame)
    pkg = frame.evidence.pkg
    files: dict[str, bytes] = {}
    linked: dict[str, str] = {}
    undrawn: list[str] = []
    for key in [*titles, *(e.key for e in appendix_figures(pkg))]:
        ctx.checkpoint()
        fid = key.split(":", 1)[1]
        try:
            files[f"figures/{fid}.png"] = render_exhibit(pkg, key, "png", frame.language)
        except Exception as exc:  # noqa: BLE001 - a chart that cannot be drawn never ends the run
            undrawn.append(f"figure {fid} was not drawn: {exc}")
        else:
            linked[key] = f"figures/{fid}.png"
    md = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        titles,
        linked,
        banner=UNCHECKED,
        polish=frame.polish,
        appendix=[a for a in appendix_of(frame) if a[2] in files],
    )
    files[PAPER] = md.encode()
    return md, zip_files(files), undrawn


__all__ = [
    "SECTION_ORDER",
    "Sentence",
    "figure_titles",
    "neutralize",
    "run",
    "section_run",
    "unchecked_paper",
]
