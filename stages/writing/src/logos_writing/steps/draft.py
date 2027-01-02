"""S11 Section Drafting: each section the model writes is a step of its own, in the order the
paper is written (Results, Discussion, Limitations, Introduction, Conclusion), each writer locked
to its section's contracts, sharing one glossary and reading what the sections before it said.
The researcher chooses how strongly the findings are worded before the Discussion, and keeps each
section as written or another writing of it. The title and abstract come last, from the finished
text. A blocked paragraph is never written."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from math import ceil
from typing import Any

from logos_contract import InteractionMode
from logos_engine import AskOption, RunContext, StepError, StepResult
from logos_engine.context import OptionFact

from logos_writing import checkpoints, craft, style
from logos_writing.bank.mapping import abstract_step_problems
from logos_writing.checkpoints import Option, Scorecard, rows_from, run_checkpoint
from logos_writing.desk import editor_comments, kept_section
from logos_writing.evidence import TESTED
from logos_writing.exhibits import (
    appendix_figures,
    exhibit_caption,
    figure_keys,
    render_exhibit,
    tables,
)
from logos_writing.feedback import Feedback
from logos_writing.free import REFUSED, leads_of, mend_answer
from logos_writing.journal import BOUNDS_USE, use_bounds
from logos_writing.limit_weighing import aside_problems
from logos_writing.moves import recipes_for
from logos_writing.paper import (
    STORY_ROLES,
    DraftParagraph,
    Frame,
    Front,
    Paper,
    ParagraphContract,
    SectionDraft,
    Sentence,
    WrittenSection,
    abstract_gap_problems,
    abstract_length_problems,
    abstract_scope,
    coverage_gaps,
    defined_before,
    draft_problems,
    free_read,
    front_problems,
    keyword_problems,
    keywords_that_stand,
    opens_the_abstract,
    printable,
    reading_little,
    said_on_condition,
    section_short_notes,
    section_too_long,
    section_words,
    unify_scales,
    with_core,
    with_placeholder,
)
from logos_writing.parallel import Firsts
from logos_writing.prompts import FRONT, SECTION
from logos_writing.render import markdown
from logos_writing.steps import bank_writing
from logos_writing.steps.common import (
    BLUEPRINT,
    DECISIONS,
    DRAFT_1,
    PACKAGE_ZIP,
    PAPER,
    PAPER_JSON,
    PROVENANCE,
    STORY_PLAN,
    WORDING,
    ask,
    brief,
    case_of,
    frame_of,
    glossary,
    out_of_time,
    planned_paragraphs,
    record_sections,
    research_decision,
    researcher_decided,
    show_draft,
    side_by_side,
    sources_brief,
    stage_event,
    statements_brief,
    time_gap,
    tree_of,
    unchecked,
    writing_ledger,
    zip_files,
)
from logos_writing.story import StoryPlan, ack_openers, story_brief
from logos_writing.structure import (
    discussion_end_problems,
    planned_definition_problems,
    point_problems,
)
from logos_writing.style import ORDER, TYPED_LABEL, VERB_OF, running, split_sentences
from logos_writing.synthesis import brief as synthesis_brief
from logos_writing.tokens import (
    CITE,
    MAX_VALUES,
    TOKEN,
    UNRESOLVED,
    VALUE_KINDS,
    cite_keys,
    token_keys,
    values_of,
)
from logos_writing.verify import SUMMING_UP, Report, name_every_exhibit, verify_paper, worded


def abstract_text(text: str, frame: Frame) -> str:
    """The abstract as the paper takes it, whoever wrote it."""
    return abstract_scope(neutralize(text, frame), frame)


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
            with_core(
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
                c,
                frame,
            ),
            frame,
        )
        for c in contracts
        if c.paragraph_id in by_id
    ]


def with_core_text(contract: ParagraphContract, frame: Frame) -> dict:
    """A contract as the writer reads it: each sentence code writes carries its text, and one
    planned with more values than a sentence prints says so (COIL run 8e6e2995: two such
    sentences were written as planned and the Results went back whole)."""
    out = contract.model_dump(mode="json")
    for plan, told in zip(contract.sentences, out["sentences"], strict=True):
        text = frame.core_of(plan, contract.paragraph_id)
        planned = len(values_of(plan.keys, frame.ledger))
        if text:
            told["core"] = text
        elif planned > MAX_VALUES:
            told["too_many_values"] = (
                f"{planned} values are planned here and a sentence prints {MAX_VALUES} at most: "
                f"print those the point needs and point at the exhibit for the rest, or write "
                f"{ceil(planned / MAX_VALUES)} sentences, each of values read together"
            )
    return out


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
    start: WrittenSection | None = None,
    bank: dict | None = None,
) -> tuple[WrittenSection, list[str]]:
    """One section from its contracts. ``strategy``: how this writing differs from the first;
    ``note``: the researcher's note on the writing they saw; ``start``: a writing to fix rather
    than write anew (the note says what to fix)."""
    spec = frame.profile.section(section_id)
    assert spec is not None
    system = SECTION.replace("{guidance}", spec.guidance).replace("{tense}", spec.tense)
    if bank:
        system += bank_writing.BANK_GUIDE
    carried = {x for c in contracts for x in c.statements}
    cited = {k for c in contracts for k in c.cites}

    def check(d: SectionDraft, final: bool) -> list[str]:
        # The step of a sentence whose paragraph has one step, or none, is filled in by code. A
        # sentence that names none of several is asked again for its trace, never held against
        # the section on the last try.
        bank_writing.settle_steps(bank, d, contracts)
        mend_answer(d, frame)
        return (
            draft_problems(d, contracts, frame)
            + aside_problems(
                section_id, [s.text for p in d.paragraphs for s in p.sentences], frame.aside
            )
            + [f"length: {p}" for p in section_too_long(section_id, d.paragraphs, frame)]
            + ([] if final else bank_writing.step_problems(bank, d, contracts))
            + bank_writing.block_problems(ctx, section_id, d, contracts, bank)
        )

    order = {c.paragraph_id: n for n, c in enumerate(contracts)}

    def whole(d: SectionDraft, before: SectionDraft | None) -> list[str]:
        """A paragraph an answer leaves out stands as the answer before it gave it, and in a fix
        as the writing it fixes has it (COIL run 8e6e2995: a fix that sent the one paragraph it
        changed was sent back for the other five, and the whole section was written again)."""
        given = {p.paragraph_id for p in d.paragraphs}
        kept = before.paragraphs if before is not None else start.paragraphs if start else []
        held = [
            p.model_copy(deep=True)
            for p in kept
            if p.paragraph_id in order and p.paragraph_id not in given
        ]
        if held:
            d.paragraphs = sorted(
                [*d.paragraphs, *held], key=lambda p: order.get(p.paragraph_id, len(order))
            )
        return []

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
                "words": list(section_words(section_id, len(contracts), frame) or spec.words),
                "moves": spec.moves,
            },
            "contracts": [with_core_text(c, frame) for c in contracts],
            # The abbreviations and study ids the reader has met by this section: any other is
            # defined where the section first uses it.
            "defined_before": sorted(defined_before(section_id, frame)),
            "recipes": recipes_for(section_id, [m for c in contracts for m in c.moves]),
            **({"bank": bank} if bank else {}),
            "statements": statements_brief(
                {k: v for k, v in frame.statements.items() if k in carried}
            ),
            "obligations": [
                frame.obligations[o].as_json()
                for c in contracts
                for o in c.obligations
                if o in frame.obligations
            ],
            "sources": sources_brief([s for s in frame.sources if s.key in cited], frame.atoms),
            **(
                {
                    "synthesis": synthesis_brief(
                        frame.synthesis, frame.atoms, frame.card_keys, frame.statements
                    )
                }
                if frame.synthesis and section_id == "discussion"
                else {}
            ),
            **{k: v for k, v in common.items() if k != "researcher_comments"},
            **({"strategy": strategy} if strategy else {}),
            **({"researcher_comments": notes} if notes else {}),
            **(
                {
                    "revise": [
                        {
                            "paragraph_id": p.paragraph_id,
                            "sentences": [
                                {"text": x.text, "role": x.role, "statements": x.statements}
                                for x in p.sentences
                            ],
                        }
                        for p in start.paragraphs
                    ]
                }
                if start is not None
                else {}
            ),
        },
        schema=SectionDraft,
        check=check,
        whole=whole,
    )
    if left and frame.synthesis is not None:
        # A draft refused only for parting with the plan is read against the source: when the
        # source's own sentence shows the plan wrong, the plan gives way and the draft is checked
        # again against it (the record stands above the plan).
        from logos_writing.revision import settle_disputes

        if settle_disputes(ask, ctx, frame, left, f"{section_id}-draft"):
            left = check(draft, True)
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
#: The section that reads every other: it is written from the first writing of each.
READS_ALL = "conclusion"
#: The sections written free ahead of their steps. All but the last need the Results only, as
#: first written, and no other section: none reads another's words. The Results' step writes them
#: at once while its own section is scored and mended, and their steps take them as written unless
#: the researcher has asked something more of them since, or chosen another wording of the claims.
#: The Conclusion is written as soon as each has its first writing, while they are judged and
#: mended: what the rounds change there is a sentence here and there, and the Conclusion's own
#: step holds it to the paper as it then stands (COIL's run waited two minutes for it alone).
WRITTEN_AHEAD = ("discussion", "limitations", "introduction", "related_work", READS_ALL)
#: The steps that write sections ahead: the Results', and the Discussion's when it writes its
#: section itself (the Results were kept as they stood, or the wording changed).
AHEAD_STEPS = ("results", "discussion")
#: Those sections as the step wrote them, each with what the researcher had asked of it then and
#: the wording its claims were held to.
AHEAD = "FreeAhead.json"


def ahead_taken(
    stored: dict, section_id: str, notes: list[str], strength: dict[str, str], used: dict
) -> dict | None:
    """What an earlier step wrote ahead of ``section_id``, when what the researcher has asked of
    it since (``notes``) and the wording its claims may take (``strength``) are what it was
    written with; else None. It is taken once (``used``): asked to write the section again, the
    step writes it anew."""
    got = stored.get(section_id)
    if used.get("taken") or section_id not in WRITTEN_AHEAD or not got:
        return None
    if got["notes"] != notes or got["strength"] != strength:
        return None
    used["taken"] = True
    return got


def held_to_paper(paper, section_id: str, paragraphs, left: list[str], faults, revise):
    """A section written before the sections beside it, held to the paper as it now stands:
    each paragraph the paper's checks (``faults``: the faults of the section with these
    paragraphs) name is said again on what they find (``revise``: the paper with the section so
    far, the paragraph, what names it, and a hold that refuses a version adding a fault), and
    what they still find is left open."""
    found = faults(list(paragraphs))
    paragraphs, left = list(paragraphs), list(left)
    for n, para in enumerate(list(paragraphs)):
        mine = re.compile(rf"^(?:paragraph )?{re.escape(para.paragraph_id)}(?![0-9])")
        named = [f for f in found if mine.match(f)]
        if not named:
            continue
        placed = paper.model_copy(
            update={
                "sections": [
                    x.model_copy(update={"paragraphs": paragraphs})
                    if x.section_id == section_id
                    else x
                    for x in paper.sections
                ]
            }
        )

        def held(new, n=n) -> str | None:
            now = [*paragraphs[:n], new, *paragraphs[n + 1 :]]
            worse = [f for f in faults(now) if f not in found]
            return worse[0] if worse else None

        paragraphs[n], still = revise(placed, para, named, held)
        left += still
    left += [f for f in faults(paragraphs) if f not in left]
    return paragraphs, left


#: Each writing of a section as it is written, so the researcher reads the first while the others
#: are written, and has them side by side when asked which to keep.
SECTION_DRAFT = "SectionDraft.json"
#: How many times the writers fix a section every writing of which breaks a hard rule.
FIX_ROUNDS = 2
#: How the writers are told what to fix: the hard rules a writing breaks and the sentences the
#: verifier finds do not follow from what they rest on.
FIX_NOTE = (
    "Fix these and change nothing else. A sentence that does not follow says only what its "
    "statements, the ledger and the sources say: drop the words the verifier names, or the "
    "sentence when nothing is left. "
)
#: Each title and abstract as it is written, for the same reason.
FRONT_DRAFT = "FrontDraft.json"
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
#: The other way to title the paper: a label never states the result (a title that does is a
#: claim no reader has yet seen argued), but it may ask the study's question.
TITLE_STRATEGY = (
    "a title that asks the question",
    "Make the title the study's question, in the key terms, with no value and no answer.",
)


def step_of(section_id: str) -> str:
    return f"draft_{section_id}"


def common_context(ctx: RunContext, frame: Frame) -> dict:
    """What every writer of the paper reads besides its own contracts."""
    outline = ctx.read_json("outline", BLUEPRINT)
    return {
        "study": brief(frame.evidence, case_of(ctx)),
        "ledger": writing_ledger(frame),
        "glossary": glossary(frame.evidence.pkg)["terms"],
        "abbreviations": glossary(frame.evidence.pkg)["abbreviations"],
        "contributions": outline["contributions"],
        "wording": wording_table(frame),
        "story": story_brief(
            StoryPlan.model_validate(ctx.read_json("outline", STORY_PLAN)), frame.statements
        ),
        **({"bank_paper": paper} if (paper := bank_writing.paper_brief(ctx)) else {}),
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


def verified(
    ctx: RunContext, frame: Frame, paper: Paper, earlier: dict | None = None
) -> tuple[int, list[str], dict]:
    """How many of the paper's model sentences the verifier finds do not follow, and why each
    does not, by its sentence id: a sentence that does not follow from what it rests on says
    what the study does not, a hard fault the writers fix before the section is kept. A section
    is read against the record the read-back reads it against: the study as code writes it
    (Data, Methods: the decision rules, the data's structure, the deviations) stands beside it,
    as in the paper, so a sentence that rests on it is not counted as one that does not
    follow. ``earlier``: the report on the writing this one mends: what passed there and stands
    in the same words is not asked again (``passed_before``: COIL run 600e28b6 read every
    sentence of the Results again after each fix, 28 to 57 seconds a round). Third, this check's
    report, for the next."""
    case = brief(frame.evidence, case_of(ctx))["case"]
    own = {s.section_id for s in paper.sections}
    record = record_sections(ctx, frame.evidence, frame.sources, frame.profile)
    beside = [s for sid, s in record.items() if sid not in own]
    full = paper.model_copy(update={"sections": [*beside, *paper.sections]})
    _, report = verify_paper(ctx, frame, full, ask, case=case, rewrite=False, earlier=earlier)
    failed = [
        f"{sid}: {'; '.join(c['why']) or 'does not follow from what it rests on'}"
        for sid, c in report.checks.items()
        if c["check"] in ("dropped", "failed")
    ]
    return len(failed), failed, report.as_json()


def said_before(
    sections: list[WrittenSection], frame: Frame
) -> list[tuple[str, str, bool, tuple[str, ...]]]:
    """The sentences of sections already written, as the repeat check reads them: (id, text,
    written by code, the statements it carries)."""
    return [
        (f"{p.paragraph_id}.s{n}", x.text, frame.trusted(x), tuple(x.statements))
        for w in sections
        for p in w.paragraphs
        for n, x in enumerate(p.sentences, start=1)
    ]


#: Where the repeat check names the earlier sentence ("says again what discussion-1.s1 said").
SAID_AGAIN = re.compile(r"says again what (\S+) said")


def _prints_result(s: Sentence, frame: Frame) -> bool:
    """A sentence that prints a result's value: a section that sums up recalls each result in
    the words it was reported in, by design."""
    return any(
        k in frame.ledger and frame.ledger[k].kind in VALUE_KINDS for k, _ in token_keys(s.text)
    )


def claim_repeat_problems(
    section: WrittenSection, earlier: list[tuple[str, str, bool, tuple[str, ...]]], frame: Frame
) -> list[str]:
    """A claim of the paper (a conclusion or an implication) said again in a later section is
    said in words that fit that place, what of it stands under a limit, what it means, never its
    whole sentence again nearly word for word, as the earlier sentence that carried the claim, or
    a statement it rests on, said it. A sentence held to the statement's own words (a point, a
    significance, research left open) is left to the said-once score, and so is one code wrote,
    or one that prints a result. The Conclusion sums the paper up: it restates each claim as it
    was approved, by design, whether the claim prints a value or says its result in words."""
    if section.section_id in SUMMING_UP:
        return []
    claims = {k for k, st in frame.statements.items() if st.type in ("conclusion", "implication")}
    carried_before = {sid: set(statements) for sid, _, _, statements in earlier}
    mine: dict[str, Sentence] = {}
    seq = [(sid, text, code) for sid, text, code, _ in earlier]
    for para in section.paragraphs:
        for n, x in enumerate(para.sentences, start=1):
            sid = f"{para.paragraph_id}.s{n}"
            mine[sid] = x
            seq.append((sid, x.text, frame.trusted(x)))
    out = []
    for issue in craft.near_repeats(seq):
        s = mine.get(issue.sentence_id)
        twin = SAID_AGAIN.match(issue.why)
        if s is None or twin is None or twin[1] not in carried_before:
            continue
        carried = sorted(set(s.statements) & claims)
        if not carried or s.role in STORY_ROLES or frame.trusted(s) or _prints_result(s, frame):
            continue
        # The earlier sentence said the same claim, or what it rests on.
        grounds = {x for c in carried for x in [c, *frame.statements[c].links_from]}
        if not carried_before[twin[1]] & grounds:
            continue
        out.append(
            f"{issue.sentence_id}: it says {', '.join(carried)} again nearly word for word, as "
            f"{twin[1]} said it; name the claim here in words that fit this place (what of it "
            "stands under this limit, or what it means), never its whole sentence again"
        )
    return out


def section_card(
    key: str,
    section: WrittenSection,
    frame: Frame,
    left: list[str],
    tree,
    unverified: list[str] = (),
    earlier: list[tuple[str, str, bool]] = (),
) -> Scorecard:
    """A written section against the rules: hard ones for each sentence, the plan and where each
    paragraph's point stands; the revision's for its craft."""
    # The condition of an implication is said once in the paragraph that carries it.
    sentences = [
        p
        for para in section.paragraphs
        for n, x in enumerate(para.sentences, start=1)
        for p in free_read(
            said_on_condition(frame.sentence_problems(f"{para.paragraph_id}.s{n}", x), para, n),
            para,
        )
    ]
    paper = Paper(title="", abstract="", keywords=[], sections=[section])
    rows = rows_from(sentences, "sentence-rules", "H")
    rows += rows_from(left, "plan", "H")
    rows += rows_from(point_problems(paper, tree) if tree else [], "points", "H")
    # A sentence that does not follow from what it rests on says what the study does not: the
    # writers fix it with the hard rules, and the whole paper's verifier rewrites or drops what
    # is left (a reader, it can be wrong, so it does not stop the run).
    rows += rows_from(list(unverified), "verifier", "M")
    rows += rows_from(
        planned_definition_problems(section, tree, frame) if tree else [],
        "definition",
        "H",
        "Schimel, Writing Science, 15.1.1",
    )
    # The section is checked on its end as the paper will be: a Discussion that ends on a limit
    # is sent back now, not found once the paper is put together.
    rows += rows_from(discussion_end_problems(paper, frame), "ending", "H")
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
    single = (
        frozenset(p.paragraph_id for _, p in tree.paragraphs() if p.single_sentence)
        if tree
        else frozenset()
    )
    shape = [
        f"{i.sentence_id}: {i.why}"
        for i in craft.paragraph_shape_issues(
            section.section_id,
            [
                (
                    para.paragraph_id,
                    [
                        (f"{para.paragraph_id}.s{n}", x.text)
                        for n, x in enumerate(para.sentences, 1)
                    ],
                )
                for para in section.paragraphs
            ],
            frame.limits,
            single,
        )
    ]
    rows += rows_from(shape, "paragraph-shape", "M", "The Craft of Research, 13.5")
    # Said twice in the section: the revision passes cut it; scored here so the writing that
    # says each thing once is the one code recommends.
    said = [
        (f"{para.paragraph_id}.s{n}", x.text, frame.trusted(x))
        for para in section.paragraphs
        for n, x in enumerate(para.sentences, start=1)
    ]
    rows += rows_from(
        [f"{i.sentence_id}: {i.why}" for i in craft.near_repeats(said)], "said-once", "M"
    )
    rows += rows_from(claim_repeat_problems(section, list(earlier), frame), "said-once-claim", "H")
    rows += rows_from(
        section_short_notes(section.section_id, section.paragraphs, frame), "length-short", "M"
    )
    return Scorecard(checkpoint=key, rows=rows)


def conclusion_decision(ctx: RunContext, frame: Frame) -> dict[str, Any] | None:
    """What the paper answers to the decision the study serves (the case's intent): within the
    claims' bounds when a claim of the record stands, else that the study cannot tell it yet and
    what it would need. Code reads the claims' assessments; the researcher chooses in a guided
    run. None when the case names no decision."""
    intent = (case_of(ctx).intent.text or "").strip()
    if not intent:
        return None
    standing = [j for j in frame.evidence.judgements if j.verdict in TESTED and not j.withheld]
    held = [j.hypothesis_id for j in frame.evidence.judgements if j.withheld]
    facts = [
        OptionFact(
            name="claims of the record that stand",
            value=len(standing),
            ref=", ".join(f"{j.hypothesis_id}.verdict" for j in standing),
        ),
        OptionFact(name="claims the producer withholds", value=len(held), ref=", ".join(held)),
    ]
    options = [
        AskOption(
            id="answer",
            label="Answer the decision within the bounds of the claims that stand",
            description="The Conclusion says what the decision can rest on, no more strongly "
            "than the claims allow, and what it cannot rest on yet",
            source_refs=[f"{j.hypothesis_id}.verdict" for j in standing],
            facts=facts,
        ),
        AskOption(
            id="not_yet",
            label="Say the study cannot yet settle the decision, and what it would need to",
            description="The Conclusion says the decision cannot rest on this study yet and "
            "names the evidence it would need",
            source_refs=[f"{j.hypothesis_id}.verdict" for j in standing] + held,
            facts=facts,
        ),
    ]
    why = (
        f"{len(standing)} claim(s) of the record stand"
        if standing
        else "no claim of the record stands"
        + (f": {', '.join(held)} withheld by the producer" if held else "")
    )
    return research_decision(
        ctx,
        "D-conclusion",
        f"The study serves a decision: {intent} What should the conclusion answer to it?",
        options,
        "answer" if standing else "not_yet",
        why,
    )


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
        stage_event(
            ctx,
            "section_skipped",
            {"section_id": section_id},
            summary=f"No {section_id.replace('_', ' ')} section in the outline: nothing to write",
        )
        return StepResult(
            outputs={SECTION_JSON: {"section_id": section_id, "paragraphs": []}, **outputs}
        )
    common = common_context(ctx, frame)
    if section_id == "limitations":
        from logos_writing.steps.contracts import limit_weights

        weights = limit_weights(ctx)
        if weights:
            common["limit_weights"] = weights
    #: What the researcher chose the Conclusion to answer, when it is not what the record speaks
    #: for: its free writer is told, and a Conclusion written ahead without it is not taken.
    chosen_answer: list[str] = []
    if section_id == "conclusion":
        decided = conclusion_decision(ctx, frame)
        if decided is not None:
            decisions.append(decided)
            chosen = next(o for o in decided["options"] if o["id"] == decided["answer"])
            common["decision_answer"] = {
                "decision": decided["question"],
                "answer": chosen["label"],
            }
            if decided["answer"] != decided["recommended"]:
                chosen_answer = [
                    f"The researcher decided, on “{decided['question']}”: {chosen['label']}. "
                    f"{chosen.get('consequence', '')}".strip()
                ]
    # A section that discusses the results reads only the values it may print: those of its
    # statements and obligations, and every value its paragraphs were planned to print.
    allowed = printable(
        section_id,
        [x for p in contracts for x in p.statements],
        [o for p in contracts for o in p.obligations],
        frame,
        reading_little(frame),
    )
    if allowed is not None:
        planned = {re.sub(r"\.(ci|lo|hi)$", "", k) for p in contracts for k in p.keys}
        common["ledger"] = writing_ledger(frame, allowed | planned)
    drafted = [
        w
        for sid in SECTION_ORDER[: SECTION_ORDER.index(section_id)]
        if (w := written_of(ctx, sid)) is not None
    ]
    common["earlier"] = {w.section_id: [p.text for p in w.paragraphs] for w in drafted}
    earlier = said_before(drafted, frame)
    common["researcher_comments"] = feedback.load(ctx, "sentence_notes") or []
    if comments := editor_comments(feedback, ctx, section_id):
        common["editor_comments"] = comments
    # With a bank snapshot: the bank's guidance for this section, at the strength it is written
    # at now (logos spec 11, WB-611a).
    bank = bank_writing.section_brief(ctx, section_id, contracts, frame.strength)
    tree = tree_of(ctx)
    key = f"S:{section_id}"
    spec = frame.profile.section(section_id)
    heading = spec.heading
    node = next((s for s in tree.sections if s.template == section_id), None) if tree else None
    # The term each paragraph uses and the one it opens on, as the plan placed them, and the
    # terms a sentence of it defines, with what each means.
    means = glossary(frame.evidence.pkg)["define"]

    def reminds(p) -> int | None:
        return next(
            (
                n
                for n, x in enumerate(p.sentences, start=1)
                for u in x.terms
                if u.placement == "remind" and u.term == p.key_term
            ),
            None,
        )

    def defines(p) -> list[dict]:
        return [
            {"sentence": n, "term": u.term, "means": means.get(u.term, "")}
            for n, x in enumerate(p.sentences, start=1)
            for u in x.terms
            if u.placement == "define"
        ]

    # Chosen over the whole paper in its order, so acknowledgments of two sections (the
    # Discussion's and the Limitations') never open alike.
    acks = ack_openers(
        [
            (p.paragraph_id, [x for n in p.sentences for x in n.statements])
            for s in (tree.sections if tree else [])
            for p in s.paragraphs
        ],
        frame.ack_levels,
        evidenced=frame.ack_evidenced,
        # What a comparison grants is said in the comparison, as what its differences bound.
        beside={
            sid
            for sid, st in frame.statements.items()
            if st.type == "acknowledgment"
            and any(
                getattr(frame.statements.get(t), "type", "") == "comparison" for t in st.links_from
            )
        },
    )
    common["threads"] = {
        p.paragraph_id: {
            # A term the paragraph shares with its section is no term of its own: it is said once,
            # in the sentence the plan reminds the reader of it, and the paragraph opens on its
            # own subject.
            **(
                {"remind": {"term": p.key_term, "sentence": reminds(p)}}
                if reminds(p)
                else {"key_term": p.key_term}
            ),
            "link_in": p.link_in,
            **({"group_term": p.group_term} if p.group_term else {}),
            **({"define": defines(p)} if defines(p) else {}),
            **({"acknowledge_with": acks[p.paragraph_id]} if p.paragraph_id in acks else {}),
        }
        for p in (node.paragraphs if node else [])
        if p.key_term or p.link_in or p.group_term or defines(p) or p.paragraph_id in acks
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

    # Written free inside its plan (the run's settings): every section a model writes but the
    # Results, which report what code computed in the plan's order.
    free = ctx.settings.section_writing == "free" and section_id != "results"
    # What this step has written so far, for the sections written beside it to read.
    beside: list[WrittenSection] = []

    def paper_now(
        sid: str, title: str, record: dict, having: Iterable[WrittenSection] = ()
    ) -> Paper:
        """The paper as it stands when section ``sid`` is written: the sections code writes,
        those written before it (``having``: beside it), and an empty ``sid``."""
        have = {**record, **{w.section_id: w for w in [*drafted, *beside, *having]}}
        order = [s["section_id"] for s in ctx.read_json("outline", BLUEPRINT)["sections"]]
        return Paper(
            title="",
            abstract="",
            keywords=[],
            sections=[
                have.get(x) or WrittenSection(section_id=x, heading=title, paragraphs=[])
                for x in order
                if x in have or x == sid
            ],
        )

    def notes_for(sid: str, note: str | None) -> list[str]:
        """What the researcher asked of section ``sid`` when it is written now."""
        return [
            *(str(x) for x in common.get("researcher_comments", [])),
            *(
                common.get("editor_comments", [])
                if sid == section_id
                else editor_comments(feedback, ctx, sid) or []
            ),
            *([note] if note else []),
            *researcher_decided(ctx, sid),
            *(chosen_answer if sid == section_id else []),
        ]

    def free_writing(
        note: str | None,
        sid: str = section_id,
        having: Iterable[WrittenSection] = (),
        first: Callable[[WrittenSection], None] | None = None,
    ):
        from logos_writing import free as freely
        from logos_writing.steps.guard import faults_of

        title = heading if sid == section_id else frame.profile.section(sid).heading
        plan = (
            contracts
            if sid == section_id
            else [
                ParagraphContract.model_validate(p)
                for p in planned_paragraphs(ctx)
                if p["section_id"] == sid and p["status"] == "ok"
            ]
        )
        record = record_sections(ctx, frame.evidence, frame.sources, frame.profile)
        paper = paper_now(sid, title, record, having)
        return freely.write_section(
            ctx,
            frame,
            sid,
            title,
            plan,
            paper,
            freely.Judge(ctx, frame, list(record.values())),
            freely.Guard(faults_of(ctx, frame)),
            notes_for(sid, note),
            first,
        )

    def writings(sections: list[str], note: str | None = None) -> list[Callable[[], Any]]:
        """Each of ``sections`` written free, a job each, to be run at once; ``note`` is for this
        step's own. The section that reads the others is last: it waits for the first writing of
        each (``READS_ALL``)."""
        firsts: Firsts[WrittenSection] = Firsts([sid for sid in sections if sid != READS_ALL])

        def job(sid: str) -> Callable[[], Any]:
            asked = note if sid == section_id else None
            if sid == READS_ALL:
                return lambda: free_writing(asked, sid, firsts.all())
            return firsts.giving(
                sid, lambda give: free_writing(asked, sid, first=give), lambda out: out.section
            )

        return [job(sid) for sid in sections]

    def ahead() -> list[str]:
        """The sections this step writes beside its own (``WRITTEN_AHEAD``), so the steps that
        follow find them written: those no earlier step wrote as they would be written now."""
        if ctx.settings.section_writing != "free" or section_id not in AHEAD_STEPS:
            return []
        planned = {p["section_id"] for p in planned_paragraphs(ctx) if p["status"] == "ok"}
        return [
            sid
            for sid in WRITTEN_AHEAD
            if sid != section_id
            and sid in planned
            and kept_section(feedback, ctx, sid) is None
            and (section_id == AHEAD_STEPS[0] or stored_ahead(sid) is None)
        ]

    def stored_ahead(sid: str, used: dict | None = None) -> dict | None:
        """What an earlier step wrote ahead of ``sid``, when it still holds (``ahead_taken``)."""
        for step in AHEAD_STEPS:
            if step == section_id or not ctx.exists(step_of(step), AHEAD):
                continue
            got = ahead_taken(
                ctx.read_json(step_of(step), AHEAD),
                sid,
                notes_for(sid, None),
                frame.strength,
                {} if used is None else used,
            )
            if got is not None:
                return got
        return None

    def kept_ahead(sections: list[str], written: list) -> dict:
        """The sections written ahead, as their steps find them."""
        return {
            sid: {
                "notes": notes_for(sid, None),
                "strength": dict(frame.strength),
                "section": w.section.model_dump(mode="json"),
                "left": w.left,
                "report": w.report,
            }
            for sid, w in zip(sections, written, strict=True)
        }

    ahead_used = {"taken": False}

    def written_ahead():
        """This section as an earlier step wrote it, when it still holds; else none
        (``stored_ahead``). Written before the sections beside it were, it is held to the paper
        as it now stands (``held_to_paper``)."""
        from logos_writing import free as freely
        from logos_writing.steps.guard import faults_of

        got = stored_ahead(section_id, ahead_used) if free else None
        if got is None:
            return None
        section = WrittenSection.model_validate(got["section"])
        record = record_sections(ctx, frame.evidence, frame.sources, frame.profile)
        paper = paper_now(section_id, heading, record)
        guard = freely.Guard(faults_of(ctx, frame))

        def faults(now) -> list[str]:
            """The paper's faults, and the claims this section says again as a section written
            beside it said them: the hard rule it is scored by, which nothing mended (COIL's
            Introduction and Limitations each kept the Discussion's sentence of the main point,
            and the paper was called not ready for it)."""
            placed = section.model_copy(update={"paragraphs": list(now)})
            return [
                *guard.section(paper, section_id, now),
                *claim_repeat_problems(placed, list(earlier), frame),
            ]

        paragraphs, left = held_to_paper(
            paper,
            section_id,
            section.paragraphs,
            list(got["left"]),
            faults,
            lambda placed, para, named, held: freely.revise_paragraph(
                ctx, frame, placed, para, named, f"ahead-{para.paragraph_id}", guard=held
            ),
        )
        return freely.Written(
            section.model_copy(update={"paragraphs": paragraphs}), left, got["report"]
        )

    # the other ways a planned section is written beside it, unless the run writes one way
    strategies = SECTION_STRATEGIES if ctx.settings.planned_alternatives else ()

    def options(note: str | None):
        versions: list[tuple[str, str, str, WrittenSection, list[str]]] = []

        def written(option_id: str, label: str, strategy: str, section, gaps) -> None:
            versions.append((option_id, label, strategy, section, gaps))
            show_draft(
                ctx,
                SECTION_DRAFT,
                {
                    "section_id": section_id,
                    "heading": heading,
                    "note": note is not None,
                    "planned": len(versions) if free else 1 + len(strategies),
                    "versions": [
                        {
                            "option_id": o,
                            "label": lab,
                            "strategy": st,
                            "paragraphs": [p.model_dump(mode="json") for p in x.paragraphs],
                        }
                        for o, lab, st, x, _ in versions
                    ],
                },
            )

        def write(call: str, **how):
            return lambda: write_section(
                ctx, section_id, contracts, frame, common, call, bank=bank, **how
            )

        planned = write(
            f"section-{section_id}" if note is None else f"section-{section_id}-note", note=note
        )
        if free:
            # Written free inside its plan. The plan's own writing is written only when the free
            # one leaves a fault or a refused sentence, and then scored beside it, so the lower
            # score is not taken. The sections written free that need no other written section
            # are written at once, for their steps to find.
            got = written_ahead() if note is None else None
            if got is None:
                others = ahead() if note is None else []
                got, *more = side_by_side(ctx, writings([section_id, *others], note))
                if others:
                    outputs[AHEAD] = kept_ahead(others, more)
            # The free writing is the paper's writing: what its writer is told by the guide's
            # rules never counts against it, and what the frame still finds it mended where it
            # is. Only a fault of the frame left after that brings the planned writing in, as a
            # fallback a run with no one to ask can take; a sentence refused at two looks is
            # the researcher's to rule on, on the free writing (v144: the planned Discussion,
            # Introduction and Conclusion cost 13, 8 and 7 minutes, and a clumsier one won once).
            written("free", f"The {heading} written free", "free", got.section, got.left)
            # without the fallback a fault left goes to the researcher; a run with no one to ask
            # (auto) still writes the planned way, as before
            fallback = ctx.settings.free_fallback or ctx.mode == InteractionMode.auto
            if fallback and [g for g in got.left if not g.startswith(REFUSED)]:
                built, left = planned()
                written("built", f"The {heading} as planned", "as planned", built, left)
            first = got.section
        else:
            # The section as planned and each other way of writing it read the same plan and
            # record, never each other: they are written at once.
            (built, left), *others = side_by_side(
                ctx,
                [
                    planned,
                    *(
                        write(f"section-{section_id}-option-{n}", strategy=steer)
                        for n, (_, steer) in enumerate(strategies, start=1)
                    ),
                ],
            )
            written(
                "built",
                f"The {heading} as written",
                "as planned" if note is None else "with your note",
                built,
                left,
            )
            for n, ((name, _), (alt, alt_left)) in enumerate(
                zip(strategies, others, strict=True), start=1
            ):
                written(
                    chr(ord("A") + n - 1), f"The {heading} written with {name}", name, alt, alt_left
                )
            first = built

        #: The verifier's report on each way, by option.
        reports: dict[str, dict] = {}

        def scored(option_id, label, strategy, section, gaps, mends=""):
            if option_id == "free":
                # Judged at two looks as it was written: what is still refused stands as the
                # verifier's rows, and the plan's paragraph rules are not its.
                refused = [g for g in gaps if g.startswith(REFUSED)]
                faults = [g for g in gaps if g not in refused]
                card = section_card(key, section, frame, faults, None, refused, earlier)
                dropped = len(refused)
            else:
                # Every way shown went through the verifier, as the paper itself will.
                dropped, unverified, reports[option_id] = verified(
                    ctx,
                    frame,
                    Paper(title="", abstract="", keywords=[], sections=[section]),
                    reports.get(mends),
                )
                card = section_card(key, section, frame, gaps, tree, unverified, earlier)
            return (
                Option(
                    option_id=option_id,
                    label=label,
                    strategy=strategy,
                    scorecard=card,
                    dropped=dropped,
                    kept=_kept(first, section),
                    changed=[]
                    if section is first
                    else [p.paragraph_id for p in section.paragraphs],
                ),
                (section, gaps),
            )

        def settled() -> list:
            """Every way scored, and the faults of the best mended."""
            # Each way is verified on its own: at once.
            out = side_by_side(ctx, [lambda v=v: scored(*v) for v in versions])
            # A hard rule every writing breaks is a fault, not a style: the writers fix it, at most
            # twice, each time told what broke and to change nothing else. What still breaks one
            # goes to the researcher (an auto run stops on it): it is never kept unseen. A sentence
            # the verifier finds does not follow is fixed in the same rounds. The free writing had
            # its rounds as it was written: only a planned one is fixed here.
            for n in range(1, FIX_ROUNDS + 1):
                ranked = [(o, x) for o, x in out if o.option_id != "free"]
                if not ranked:
                    break
                best = min((o for o, _ in ranked), key=lambda o: (o.scorecard.h_failed, o.dropped))
                done = min((o for o, _ in out), key=lambda o: (o.scorecard.h_failed, o.dropped))
                if not (done.scorecard.h_failed or done.dropped) or out_of_time(ctx):
                    break
                if not (best.scorecard.h_failed or best.dropped):
                    break
                fix = "; ".join(
                    f"{r.rule}{f' at {r.locator}' if r.locator else ''}: {r.note}"
                    for r in best.scorecard.rows
                    if (r.kind == "H" or r.rule == "verifier") and not r.passed
                )
                base = next(x for o, x in ranked if o.option_id == best.option_id)[0]
                fixed, fixed_left = write_section(
                    ctx,
                    section_id,
                    contracts,
                    frame,
                    common,
                    f"section-{section_id}-fix-{n}",
                    note=f"{FIX_NOTE}{fix}",
                    start=base,
                    bank=bank,
                )
                written(
                    f"F{n}", f"The {heading} with its hard rules fixed", "fixed", fixed, fixed_left
                )
                out.append(scored(*versions[-1], mends=best.option_id))
            return out

        # The sections that need only the Results as first written are written while the Results
        # are scored and mended: the two took four and five minutes, one after the other (I16).
        others = ahead() if section_id == AHEAD_STEPS[0] and note is None else []
        beside.append(first)
        out, *more = side_by_side(ctx, [settled, *writings(others)])
        beside.clear()
        if others:
            outputs[AHEAD] = kept_ahead(others, more)
        return out, {SECTION_JSON: ("writing.section/v1", first.model_dump(mode="json"))}

    (section, left), decision = run_checkpoint(
        ctx,
        feedback,
        key,
        f"Which writing of the {heading} should the paper keep?",
        options,
        ask_researcher=ctx.settings.review_depth == "full",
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


def front_card(
    front: Front,
    frame: Frame,
    left: list[str],
    body: list[str] | None = None,
    unverified: list[str] = (),
) -> Scorecard:
    rows = rows_from(front_problems(front, frame, final=True), "front-rules", "H")
    # the finished paper is refused for it, so it is mended here (COIL run 600e28b6: an abstract
    # of 254 words was shown with no hard rule failing, and the editor returned the paper for it)
    rows += rows_from(abstract_length_problems(front.abstract, frame), "abstract-length", "H")
    rows += rows_from(list(unverified), "verifier", "M")
    if body is not None:
        rows += rows_from(
            keyword_problems(front.keywords, front.title, body, frame), "keywords", "H"
        )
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


def main_limits(frame: Frame) -> list[str]:
    """The limits an abstract states one of (it reports the main limitation, never left out:
    without it the abstract is stronger than the body): the record's flags on the results the
    main point rests on, then the conditions that bound the scope of every claim."""
    kinds = {o.obligation_id: o.kind for o in frame.evidence.obligations}
    flags = [x for x in use_bounds(frame.statements) if x not in BOUNDS_USE]
    scope = [
        sid
        for sid, st in frame.statements.items()
        if st.type == "limitation"
        and (sid == "LIM-time-split" or any(kinds.get(o) == "condition" for o in st.obligations))
    ]
    return [x for x in dict.fromkeys([*flags, *scope]) if x in frame.statements]


def abstract_limit_gaps(report: Report, limits: list[str]) -> list[str]:
    """The abstract states a main limit when a claim of one of its sentences, as the verifier
    passed it, rests on one; otherwise the gap goes to the researcher with the paper."""
    if not limits:
        return []
    stated = {
        x.removeprefix("S:")
        for sid, c in report.checks.items()
        if sid.startswith("abstract.s") and c["check"] != "dropped"
        for x in c.get("spans", [])
    }
    if stated & set(limits):
        return []
    return [
        "front: the abstract states none of the main limits ("
        + ", ".join(limits)
        + "); an abstract without its main limitation is stronger than the body"
    ]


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
        for sid, section in record_sections(
            ctx, frame.evidence, frame.sources, frame.profile
        ).items()
        if sid in order
    }
    for sid in order:
        if sid not in written and (w := written_of(ctx, sid)) is not None:
            written[sid] = w
    sections = name_every_exhibit([written[s] for s in order if s in written], frame)
    # Imported here: the whole read builds on the read-back, which imports this module.
    from logos_writing.revision import PLAN_REVISIONS
    from logos_writing.steps.whole import WHOLE_READ_JSON, settle

    # The body the title and abstract are written from, as it stands when they are.
    now = {"sections": sections}

    def body_now() -> list[dict]:
        return [
            {"section_id": s.section_id, "paragraphs": [p.text for p in s.paragraphs]}
            for s in now["sections"]
        ]

    def texts_now() -> list[str]:
        return [x for sec in body_now() for x in sec["paragraphs"]]

    condition = frame.story.condition if frame.story else None
    gap = frame.statements.get(condition) if condition else None
    common = common_context(ctx, frame)
    front_notes = [
        c for c in editor_comments(feedback, ctx) if " at title" in c or " at abstract" in c
    ] + researcher_decided(ctx, "abstract")

    limits = main_limits(frame)
    front_bank = bank_writing.front_brief(ctx)
    abstract_moves = bank_writing.abstract_moves_brief(ctx)

    def front_check(f: Front, final: bool) -> list[str]:
        body = texts_now()
        f.keywords = keywords_that_stand(f.keywords, f.title, body, frame)
        return (
            front_problems(f, frame, final=final)
            + keyword_problems(f.keywords, f.title, body, frame)
            + (
                abstract_step_problems(
                    abstract_moves, f.abstract_steps, len(style.split_sentences(f.abstract))
                )
                if abstract_moves
                else []
            )
        )

    def write_front(name: str, strategy: str = "", note: str | None = None):
        return ask(
            ctx,
            name,
            role="stage",
            system=FRONT
            + (bank_writing.FRONT_GUIDE if front_bank else "")
            + (bank_writing.FRONT_MOVES if abstract_moves else ""),
            task={
                "kind": "front",
                "working_title": outline["working_title"],
                "predictive": frame.evidence.pkg.protocol.specification.claim_kind == "predictive",
                "key_terms": frame.key_terms,
                **opens_the_abstract(frame),
                "gap": gap.text if gap else "",
                "objective": frame.evidence.pkg.protocol.specification.objective,
                "limits": {x: worded(frame.statements[x]) for x in limits},
                **({"leads": leads} if (leads := leads_of(frame)) else {}),
                "abstract_words": list(frame.profile.abstract_words),
                "body": body_now(),
                "ledger": common["ledger"],
                "wording": common["wording"],
                "glossary": common["glossary"],
                **(
                    {"bank_front": front_bank, "bank_paper": common["bank_paper"]}
                    if front_bank
                    else {}
                ),
                **({"abstract_moves": abstract_moves} if abstract_moves else {}),
                **({"strategy": strategy} if strategy else {}),
                **({"researcher_comments": [note]} if note else {}),
                **({"editor_comments": front_notes} if front_notes else {}),
            },
            schema=Front,
            check=front_check,
        )

    free = ctx.settings.section_writing == "free"
    free_front: dict[str, Any] = {}

    def free_abstract(note: str | None):
        from logos_writing import free as freely
        from logos_writing.steps.guard import faults_of

        record = record_sections(ctx, frame.evidence, frame.sources, frame.profile)
        body = Paper(title="", abstract="", keywords=[], sections=now["sections"])
        return freely.write_abstract(
            ctx,
            frame,
            body,
            freely.Judge(ctx, frame, list(record.values())),
            freely.Guard(faults_of(ctx, frame)),
            limits,
            [*front_notes, *([note] if note else [])],
        )

    #: The verifier's findings on each way of writing them, and its report, by option.
    unread: dict[str, list[str]] = {}
    reports: dict[str, dict] = {}

    def drawn(note: str | None) -> tuple:
        """The ways of writing the title and abstract, each scored, with the faults of the best
        mended: what ``mended`` mends further, and the ways."""
        versions: list[tuple[str, str, str, Front, list[str]]] = []

        def written(option_id: str, label: str, strategy: str, front: Front, gaps) -> None:
            versions.append((option_id, label, strategy, front, gaps))
            show_draft(
                ctx,
                FRONT_DRAFT,
                {
                    "note": note is not None,
                    "planned": 2,
                    "versions": [
                        {
                            "option_id": o,
                            "label": lab,
                            "strategy": st,
                            "title": neutralize(f.title, frame),
                            "abstract": abstract_text(f.abstract, frame),
                            "keywords": f.keywords,
                        }
                        for o, lab, st, f, _ in versions
                    ],
                },
            )

        name, steer = TITLE_STRATEGY
        # The title and abstract as planned and the other ways read the same paper: at once.
        (built, left), (alt, alt_left), *more = side_by_side(
            ctx,
            [
                lambda: write_front("front" if note is None else "front-note", note=note),
                lambda: write_front("front-option-1", strategy=steer),
                *([lambda: free_abstract(note)] if free else []),
            ],
        )
        written(
            "built",
            "The title and abstract as written",
            "as planned" if note is None else "with your note",
            built,
            left,
        )
        written("A", f"The title and abstract with {name}", name, alt, alt_left)
        if more:
            # The abstract written free from the finished body, under the planned title.
            text, free_left, report = more[0]
            free_front.update(text=text, report=report)
            written(
                "free",
                "The abstract written free, under the title as written",
                "free",
                built.model_copy(update={"abstract": text, "abstract_steps": []}),
                free_left,
            )

        def scored(option_id, label, strategy, front, gaps, mends=""):
            paper = Paper(
                title=neutralize(front.title, frame),
                abstract=abstract_text(front.abstract, frame),
                keywords=front.keywords,
                sections=[],
            )
            if option_id == "free":
                # Its abstract was judged at two looks as it was written; the title is the
                # planned one's, read as it is.
                refused = [g for g in gaps if REFUSED in g]
                dropped, unverified, reports[option_id] = verified(
                    ctx, frame, paper.model_copy(update={"abstract": ""})
                )
                dropped, unverified = dropped + len(refused), [*unverified, *refused]
                gaps = [g for g in gaps if g not in refused]
            else:
                dropped, unverified, reports[option_id] = verified(
                    ctx, frame, paper, reports.get(mends)
                )
            unread[option_id] = unverified
            return (
                Option(
                    option_id=option_id,
                    label=label,
                    strategy=strategy,
                    scorecard=front_card(front, frame, gaps, texts_now(), unverified),
                    dropped=dropped,
                    # Written free, the abstract is the one built first: a tie goes to it.
                    kept=1.0 if option_id == ("free" if free else "built") else 0.0,
                    changed=[] if option_id == "built" else ["title", "abstract"],
                ),
                (front, gaps),
            )

        def mended(out: list) -> list:
            """What breaks a hard rule, or does not follow, fixed at most twice, as a section's."""
            done = sum(o.option_id.startswith("F") for o, _ in out)
            for n in range(done + 1, FIX_ROUNDS + 1):
                best = min((o for o, _ in out), key=lambda o: (o.scorecard.h_failed, o.dropped))
                if not (best.scorecard.h_failed or best.dropped) or out_of_time(ctx):
                    break
                fix = "; ".join(
                    f"{r.rule}{f' at {r.locator}' if r.locator else ''}: {r.note}"
                    for r in best.scorecard.rows
                    if (r.kind == "H" or r.rule == "verifier") and not r.passed
                )
                base = next(x for o, x in out if o.option_id == best.option_id)[0]
                fixed, fixed_left = write_front(
                    f"front-fix-{n}",
                    note=(
                        f"Revise this title and abstract: title {base.title!r}; abstract "
                        f"{base.abstract!r}; keywords {base.keywords}. {FIX_NOTE}{fix}"
                    ),
                )
                written(
                    f"F{n}",
                    "The title and abstract with their faults fixed",
                    "fixed",
                    fixed,
                    fixed_left,
                )
                out.append(scored(*versions[-1], mends=best.option_id))
            return out

        # Each way is verified on its own: at once.
        out = side_by_side(ctx, [lambda v=v: scored(*v) for v in versions])
        return mended(out), mended

    drafted = texts_now()

    def reread(option: Option, held: tuple) -> tuple:
        """A way written from the body as drafted, held to the body as it now stands: its
        keywords are read in the text (``keyword_problems``); the rest of it was read against
        the record alone."""
        front, gaps = held
        before = keyword_problems(front.keywords, front.title, drafted, frame)
        after = keyword_problems(front.keywords, front.title, texts_now(), frame)
        if before == after:
            return option, held
        gaps = [g for g in gaps if g not in before]
        if option.option_id != "free":
            gaps += after
        card = front_card(front, frame, gaps, texts_now(), unread[option.option_id])
        return option.model_copy(update={"scorecard": card}), (front, gaps)

    # The title and abstract state the record's results by their marks and are read against the
    # record alone, so they are written while the body is read whole and edited; what of them
    # rests on the body's words is read again on the body as it then stands (I05's trial: four
    # minutes one after the other).
    (settled, whole_read, whole_gaps), first = side_by_side(
        ctx,
        [
            lambda: settle(
                ctx, frame, Paper(title="", abstract="", keywords=[], sections=sections)
            ),
            lambda: drawn(None),
        ],
    )
    # The paper's comparisons, held to the plan once more before the gates: a refusal that only
    # parts with the plan is read against the source, and where the source shows the plan wrong
    # the plan gives way and code's sentences of the comparison follow it.
    if frame.synthesis is not None:
        from logos_writing.gates import synthesis_problems
        from logos_writing.revision import rebound, settle_disputes

        before = frame.synthesis
        if settle_disputes(ask, ctx, frame, synthesis_problems(settled, frame), "final"):
            settled = rebound(settled, before, frame.synthesis, frame.card_keys)
    sections = settled.sections
    now["sections"] = sections
    ahead = [first]

    def options(note: str | None):
        if note is None and ahead:
            out, mended = ahead.pop()
            return mended([reread(o, held) for o, held in out]), {}
        return drawn(note)[0], {}

    (front, left), decision = run_checkpoint(
        ctx,
        feedback,
        "S:front",
        "Which title and abstract should the paper keep?",
        options,
        ask_researcher=ctx.settings.review_depth == "full",
        stop_on_hard=False,
    )
    gaps = [*whole_gaps, *(f"front: {p}" for p in left), *time_gap(ctx)]
    # The title and abstract the researcher kept, with what still does not follow rewritten or
    # dropped, as the body's was; each is read against the record alone, as when it was scored.
    record = record_sections(ctx, frame.evidence, frame.sources, frame.profile)
    # An abstract written free was judged at two looks as it was written: when every sentence
    # of it passed, it is not judged again nor rewritten alone; the title is.
    judged = (
        abstract_text(front.abstract, frame)
        if decision.option_id == "free" and not free_front["report"]["kept_though_refused"]
        else ""
    )
    last_look = lambda: verify_paper(  # noqa: E731
        ctx,
        frame,
        Paper(
            title=neutralize(front.title, frame),
            abstract=abstract_text(front.abstract, frame),
            abstract_judged=judged,
            keywords=front.keywords,
            sections=list(record.values()),
        ),
        ask,
        case=brief(frame.evidence, case_of(ctx))["case"],
        rewrite=True,
        audit=False,
        # What passed when this way of writing them was scored is not asked again: the same
        # words against the same record, a second reading now and then refuses them.
        earlier=reports.get(decision.option_id),
    )
    # The body stands: it is read back against the frozen claims while the title and abstract
    # get their last look, for the read-back's step to find.
    from logos_writing.steps.readback import READ_AHEAD, read_claims, said_in

    whole = Paper(title="", abstract="", keywords=[], sections=sections)
    if ctx.settings.stop_after == "draft":
        (checked, front_report), read_ahead = last_look(), {}
    else:
        (checked, front_report), (claims, unread_left) = side_by_side(
            ctx, [last_look, lambda: read_claims(ctx, frame, whole)]
        )
        read_ahead = {
            "said": said_in(whole),
            "claims": [c.model_dump(mode="json") for c in claims],
            "left": unread_left,
        }
    gaps += abstract_limit_gaps(front_report, limits)
    gaps += coverage_gaps(Paper(title="", abstract="", keywords=[], sections=sections), frame)
    # The step of each abstract sentence holds while the verifier left its sentences as written.
    kept_steps = len(style.split_sentences(checked.abstract)) == len(front.abstract_steps)
    paper = Paper(
        title=checked.title,
        abstract=checked.abstract,
        keywords=[running(k) for k in front.keywords],
        abstract_steps=front.abstract_steps if kept_steps else [],
        sections=sections,
    )
    paper = unify_scales(paper, frame)
    if judged and paper.abstract == checked.abstract:
        paper = paper.model_copy(update={"abstract_judged": paper.abstract})
    md = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        polish=frame.polish,
    )
    printed, package, undrawn = unchecked_paper(ctx, frame, paper)
    gaps += undrawn
    if ctx.settings.stop_after == "draft":
        # The run ends on the first draft, not read back or reviewed: it publishes it unchecked.
        state = checkpoints.load_state(ctx, feedback)
        paragraphs = [p for s in paper.sections for p in s.paragraphs]
        stage_event(
            ctx,
            "draft_published",
            {
                "sections": len(paper.sections),
                "paragraphs": len(paragraphs),
                "sentences": sum(len(p.sentences) for p in paragraphs),
                "checkpoints": {k: v.get("status") for k, v in sorted(state.items())},
            },
            summary=f"First draft of {len(paper.sections)} sections, not yet read back",
        )
    return StepResult(
        outputs={
            DRAFT_1: md,
            WHOLE_READ_JSON: whole_read,
            **({READ_AHEAD: read_ahead} if read_ahead else {}),
            # The plan as the reading of the whole paper revised it, with each revision's basis.
            PLAN_REVISIONS: {"revisions": frame.plan_revisions},
            # What the run publishes if it stops before the final checks (a token cap): never
            # ready, and with its figures.
            PAPER: printed,
            PACKAGE_ZIP: package,
            PROVENANCE: {"sentences": provenance(paper)},
            PAPER_JSON: paper.model_dump(mode="json"),
            **bank_outputs(ctx, paper, frame.strength),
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


def bank_outputs(ctx: RunContext, paper: Paper, strength: dict[str, str]) -> dict:
    """For a run with a Writing Bank snapshot: each sentence's trace (logos spec 11, WB-702) and
    what the bank's rules found in the paper, for the run's checklist."""
    contracts = [ParagraphContract.model_validate(p) for p in planned_paragraphs(ctx)]
    trace = bank_writing.trace(ctx, paper, contracts, strength)
    if trace is None:
        return {}
    checks = bank_writing.paper_checks(ctx, paper, contracts) or {}
    checks["untraced"] = trace["untraced"]
    checks["convergence"] = bank_writing.convergence(ctx, contracts)
    return {bank_writing.TRACE_FILE: trace, bank_writing.CHECKS_FILE: checks}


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
        banner=unchecked(ctx),
        polish=frame.polish,
        appendix=[a for a in appendix_of(frame) if a[2] in files],
    )
    files[PAPER] = md.encode()
    return md, zip_files(files), undrawn


__all__ = [
    "SECTION_DRAFT",
    "SECTION_ORDER",
    "Sentence",
    "abstract_text",
    "figure_titles",
    "neutralize",
    "run",
    "section_run",
    "unchecked_paper",
]
