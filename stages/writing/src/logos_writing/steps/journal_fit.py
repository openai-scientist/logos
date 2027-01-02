"""S13 Journal Fit & Language Alignment: revise the read-back draft from the whole to the word, and
measure it against the journal profile, without changing what any sentence says.

The read-back was the first pass (does each sentence say only what the argument allows). Four
more follow, in the order of *The Craft of Research* (13.1): the reverse outline (the frame of
the paper and its main point), flow and terms (old before new, topic strings, key terms), concision
and the sentence (characters as subjects, actions as verbs, Gastel and Day's plain words), and
consistency across sections (nothing said twice, one label for one thing). Code finds what each
pass should look at; the stage model rewrites those sentences; code keeps a rewrite only when it
keeps the values, citations and strength of the sentence it replaces. Safe substitutions are made
by code. Then a reader who never saw the plan reads the Introduction, the first paragraph of each
section and the Conclusion and says what the paper argues (13.6); what that reader missed goes back
to the reverse outline once. Journal fit is not scientific quality: what does not fit is listed,
not forced."""

from __future__ import annotations

import re
from collections import Counter

from logos_engine import RunContext, StepResult
from pydantic import BaseModel

from logos_writing import craft, style
from logos_writing.edits import Faults, broken_form
from logos_writing.evidence import required_verdicts
from logos_writing.exhibits import tables
from logos_writing.paper import (
    DEFINED_ABBREV,
    STORY_ROLES,
    Frame,
    Paper,
    Sentence,
    free_paragraph,
    one_sentence_problems,
    own_words,
    restated_elsewhere,
    restates,
    subreason_issues,
)
from logos_writing.prompts import COLD_READ, REVISION_PASS
from logos_writing.render import markdown
from logos_writing.steps.common import (
    ADAPTED_DRAFT,
    FIT_REPORT,
    PAPER_JSON,
    ask,
    frame_of,
    glossary,
    latest_paper,
    planned_paragraphs,
    stage_event,
    tree_of,
)
from logos_writing.steps.contracts import group_term_problems
from logos_writing.steps.draft import figure_titles
from logos_writing.steps.guard import faults_of
from logos_writing.structure import (
    definition_issues,
    definition_problems,
    structure_issues,
    structure_problems,
)
from logos_writing.tokens import cite_keys, token_keys
from logos_writing.tree import ManuscriptTree


class Edit(BaseModel):
    sentence_id: str
    text: str


class EditsOut(BaseModel):
    edits: list[Edit]


def same_meaning(before: Sentence, after: str, frame: Frame) -> str | None:
    """Why an edit changes what the sentence says, or None when it keeps it."""
    if Counter(token_keys(before.text)) != Counter(token_keys(after)):
        return "the values or exhibits changed"
    if Counter(cite_keys(before.text)) != Counter(cite_keys(after)):
        return "the citations changed"
    if style.ORDER[style.strength_of(after)] > style.ORDER[style.strength_of(before.text)]:
        return "the claim became stronger"
    for word in (style.SIGNIFICANT, style.CAUSAL):
        if len(word.findall(after)) > len(word.findall(before.text)):
            return f"“{word.search(after)[0]}” claims what the evidence does not"
    new = before.model_copy(update={"text": after})
    if len(frame.sentence_problems("s", new)) > len(frame.sentence_problems("s", before)):
        return "the edit broke a rule the sentence kept"
    return None


def measure(paper: Paper, frame: Frame) -> dict:
    body = [s.text for _, s in paper.sentences()]
    words = {s.section_id: sum(style.words(p.text) for p in s.paragraphs) for s in paper.sections}
    total = sum(words.values()) or 1
    paragraphs = [style.words(p.text) for s in paper.sections for p in s.paragraphs]
    cites = sum(len(cite_keys(t)) for t in body)
    sections = []
    for s in paper.sections:
        spec = frame.profile.section(s.section_id)
        low, high = spec.words if spec else (0, 0)
        sections.append(
            {
                "section_id": s.section_id,
                "words": words[s.section_id],
                "share": round(words[s.section_id] / total, 3),
                "budget": [low, high],
                "fits": low * 0.8 <= words[s.section_id] <= high * 1.2,
            }
        )
    return {
        "words": total,
        "sections": sections,
        "readability": style.readability(body).as_json(),
        "mean_paragraph_words": round(sum(paragraphs) / (len(paragraphs) or 1), 1),
        "citations_per_1000_words": round(1000 * cites / total, 1),
        "undefined_abbreviations": style.undefined_abbreviations(body, frame.abbreviations),
    }


class ColdRead(BaseModel):
    paraphrase: str
    main_point: str


def _outline(paper: Paper) -> list[tuple[str, list[tuple[str, list[tuple[str, Sentence]]]]]]:
    """Each section's paragraphs with their sentences, by id."""
    return [
        (
            s.section_id,
            [
                (
                    p.paragraph_id,
                    [(f"{p.paragraph_id}.s{i}", x) for i, x in enumerate(p.sentences, 1)],
                )
                for p in s.paragraphs
            ],
        )
        for s in paper.sections
    ]


def as_issues(problems: list[str], no: int) -> list[craft.Issue]:
    """Problems that name their sentence ("results-2.s3: …"), as issues of a pass."""
    out = []
    for p in problems:
        where, _, why = p.partition(": ")
        out.append(craft.Issue(where, no, why or p))
    return out


def pass_issues(
    no: int,
    paper: Paper,
    frame: Frame,
    tree: ManuscriptTree | None = None,
    define: list[str] = (),
) -> list[craft.Issue]:
    """What one pass of the revision looks at, on the paper as it now stands. ``tree``: the
    planned paper, whose arcs and links the passes keep; ``define``: the terms to define at their
    first use."""
    out: list[craft.Issue] = []
    if no == craft.REVERSE_OUTLINE:
        out += as_issues(structure_problems(paper, frame, tree), no)
        out += subreason_issues(paper, frame)
    if no in (craft.REVERSE_OUTLINE, craft.FLOW):
        out += [i for i in structure_issues(paper, frame, tree) if i.pass_no == no]
    if no == craft.SENTENCE:
        out += as_issues(definition_problems(paper, frame, define), no)
        out += definition_issues(paper, frame, define)
    out += _pass_issues(no, paper, frame)
    # A sentence the researcher set a word policy aside for is not held to it.
    off = tree.detached() if tree is not None else {}
    return [i for i in out if not (i.policy and i.policy in off.get(i.sentence_id, set()))]


def _pass_issues(no: int, paper: Paper, frame: Frame) -> list[craft.Issue]:
    """The craft rules of each sentence, paragraph and section that the pass looks at."""
    out: list[craft.Issue] = []
    every = []
    for section_id, paragraphs in _outline(paper):
        model = [
            (pid, [(sid, x.text) for sid, x in ss if not frame.trusted(x)])
            for pid, ss in paragraphs
        ]
        earlier = ""
        for (pid, ss), (_, whole) in zip(model, paragraphs, strict=True):
            if no in (craft.FLOW, craft.SENTENCE):
                found = craft.paragraph_issues(
                    pid, ss, section_id, frame.key_terms, earlier, limits=frame.limits
                )
                out += [i for i in found if i.pass_no == no]
            if no == craft.SENTENCE:
                for sid, x in whole:
                    if frame.trusted(x):
                        continue
                    measured = not x.statements and bool(token_keys(x.text))
                    out += craft.class_label_issues(sid, x.text, frame.class_labels)
                    out += craft.sentence_issues(
                        sid,
                        x.text,
                        section_id,
                        measured=measured,
                        story=x.role in STORY_ROLES,
                        characters=set(frame.terms) | set(frame.key_terms),
                        cites_per_bracket=frame.profile.cites_per_bracket,
                    )
            earlier = " ".join(t for _, t in ss)
        out += [
            i
            for i in craft.section_issues(section_id, model, frame.key_terms, frame.limits)
            if i.pass_no == no
        ]
        whole = [(pid, [(sid, x.text) for sid, x in ss]) for pid, ss in paragraphs]
        out += [
            i
            for i in craft.paragraph_shape_issues(section_id, whole, frame.limits)
            if i.pass_no == no
        ]
        if no == craft.SENTENCE and section_id == "introduction" and whole and whole[0][1]:
            first, text = whole[0][1][0]
            out += craft.opening_issues(first, text, frame.brief)
        if no == craft.FLOW and section_id == "discussion":
            out += craft.discussion_openers(model)
        every += [(sid, x.text, frame.trusted(x)) for _, ss in paragraphs for sid, x in ss]
    if no == craft.CONSISTENCY:
        told = dict(paper.sentences())
        out += [
            i
            for i in craft.near_repeats(every)
            if not restated_elsewhere(i, told[i.sentence_id], frame)
        ]
        out += interval_label_issues(every)
    return out


#: The two ways a paper may label its intervals; it keeps to one.
CI_LABEL = re.compile(r"\b95% CI\b|\bconfidence interval\b")


def interval_label_issues(sentences: list[tuple[str, str, bool]]) -> list[craft.Issue]:
    """One label for an interval through the paper: the code writes "95% interval", so a
    sentence that says "95% CI" is out of step."""
    return [
        craft.Issue(
            sid, craft.CONSISTENCY, "the paper calls its intervals “95% interval”: use that label"
        )
        for sid, text, code in sentences
        if not code and CI_LABEL.search(text)
    ]


def outline_findings(paper: Paper, frame: Frame) -> tuple[list[str], list[str]]:
    """The reverse outline (13.2): each section's first sentence, read in order, and what the
    frame of the paper misses: the main point at the end of the Introduction and at the start of
    the Conclusion (16.6, 16.8.1)."""
    view, missing = [], []
    point_ids = {frame.story.message} if frame.story and frame.story.message else set()
    for s in paper.sections:
        first = s.paragraphs[0].sentences[0] if s.paragraphs and s.paragraphs[0].sentences else None
        if first is not None:
            view.append(f"{s.heading}: {first.text}")
    if point_ids:
        intro = paper.section("introduction")
        if intro and intro.paragraphs:
            last = intro.paragraphs[-1].sentences[-1:]
            if not last or not point_ids & set(last[0].statements):
                missing.append("the Introduction does not end on the main point")
        conclusion = paper.section("conclusion")
        if conclusion and conclusion.paragraphs:
            head = conclusion.paragraphs[0].sentences[:1]
            if not head or not point_ids & set(head[0].statements):
                missing.append("the Conclusion does not open with the main point")
    return view, missing


def cold_read_problems(read: ColdRead, frame: Frame, message: str) -> list[str]:
    """What a reader who saw only the Introduction, each section's first paragraph and the
    Conclusion did not take away (13.6). ``message``: the main point as the paper words it."""
    out = []
    terms = [t for t in frame.key_terms if t]
    if terms and sum(craft.has_term(read.paraphrase, t) for t in terms) < 2:
        out.append("the reader's summary uses fewer than two of the paper's key terms")
    if frame.story and frame.story.consequence:
        problem = own_words(frame.story.consequence)
        if problem and len(problem & style.stems(read.paraphrase)) < 0.3 * len(problem):
            out.append("the reader's summary does not say what problem the paper answers")
    for hid in required_verdicts(frame.evidence.judgements, frame.evidence.pkg):
        finding = next(
            (
                s
                for s in frame.statements.values()
                if s.type == "finding" and s.hypothesis_id == hid
            ),
            None,
        )
        words = own_words(finding.text) if finding else set()
        if hid not in read.paraphrase and (
            not words or len(words & style.stems(read.paraphrase)) < 0.3 * len(words)
        ):
            out.append(f"the reader's summary does not give the outcome of {hid}")
    shared = [t for t in terms if craft.has_term(read.main_point, t) and craft.has_term(message, t)]
    if terms and len(shared) < 2:
        out.append("the main point the reader took shares fewer than two key terms with the plan's")
    return out


def cold_view(paper: Paper, frame: Frame) -> str:
    """The parts a cold reader sees: the Introduction, the first paragraph of each other
    section, the Conclusion; never the title, the abstract or the plan."""
    sections = [
        s.model_copy(
            update={
                "paragraphs": s.paragraphs
                if s.section_id in ("introduction", "conclusion")
                else s.paragraphs[:1]
            }
        )
        for s in paper.sections
    ]
    skim = paper.model_copy(
        update={"sections": sections, "back_matter": [], "title": "", "abstract": ""}
    )
    return markdown(skim, frame.ledger, frame.sources, tables(frame.evidence), figure_titles(frame))


def revise_pass(
    ctx: RunContext,
    no: int,
    paper: Paper,
    frame: Frame,
    issues: list[craft.Issue],
    faults: Faults | None = None,
) -> tuple[Paper, list[dict], list[str]]:
    """One pass: the model rewrites the sentences the issues name, and code keeps a rewrite only
    when it says the same thing and keeps the paper's form (``faults``)."""
    current = dict(paper.sentences())
    reasons: dict[str, list[str]] = {}
    for i in issues:
        # A sentence of a section written free is never rewritten alone: its paragraph was
        # edited for its reader and judged as it was written (spec 15, 5.6).
        if (
            i.sentence_id in current
            and not frame.trusted(current[i.sentence_id])
            and not free_paragraph(i.sentence_id.rsplit(".s", 1)[0])
        ):
            reasons.setdefault(i.sentence_id, []).append(i.why)
    if not reasons:
        return paper, [], []
    wanted = [
        {
            "sentence_id": sid,
            "text": current[sid].text,
            "reasons": why,
            **({"windows": craft.diagnose(current[sid].text)} if no == craft.SENTENCE else {}),
            **({"keep_one_sentence": True} if current[sid].role in STORY_ROLES else {}),
        }
        for sid, why in reasons.items()
    ]
    out, left = ask(
        ctx,
        f"pass-{no}",
        role="stage",
        system=REVISION_PASS,
        task={
            "kind": "revision_pass",
            "pass": craft.PASS_NAMES[no],
            "key_terms": frame.key_terms,
            "sentences": wanted,
        },
        schema=EditsOut,
        check=lambda o, final: [
            f"unknown sentence {e.sentence_id}" for e in o.edits if e.sentence_id not in reasons
        ],
    )
    edits = []
    before: Counter | None = None
    for e in sorted(out.edits, key=lambda e: _place(e.sentence_id), reverse=True):
        if e.sentence_id not in current or e.text.strip() == current[e.sentence_id].text:
            continue
        if not e.text.strip():
            why = (
                droppable(paper, e.sentence_id, frame, reasons.get(e.sentence_id, []))
                if no == craft.CONSISTENCY
                else "left empty"
            )
        else:
            why = same_meaning(current[e.sentence_id], e.text, frame)
        story = current[e.sentence_id].role in STORY_ROLES
        if why is None and story and len(style.split_sentences(e.text)) > 1:
            why = "a sentence the story plans was split"
        if why is None and no == craft.SENTENCE:
            why = loosened(paper, e.sentence_id, e.text)
        if why is None and faults is not None:
            if before is None:
                before = faults(paper)
            why = broken_form(before, _set(paper, e.sentence_id, e.text), faults)
        edits.append(
            {
                "pass": no,
                "sentence_id": e.sentence_id,
                "reasons": reasons.get(e.sentence_id, []),
                "before": current[e.sentence_id].text,
                "after": e.text,
                "kept": why is None,
                "reverted_because": why,
            }
        )
        if why is None:
            paper = _set(paper, e.sentence_id, e.text)
            before = None
            stage_event(
                ctx,
                "revision_change",
                {
                    "sid": e.sentence_id,
                    "before": current[e.sentence_id].text,
                    "after": e.text,
                    "rule": reasons.get(e.sentence_id, []),
                    "pass": craft.PASS_NAMES[no],
                },
                summary=f"{craft.PASS_NAMES[no]}: revised {e.sentence_id}",
            )
    return paper, edits, [f"pass {no}: {p}" for p in left]


def droppable(paper: Paper, sentence_id: str, frame: Frame, reasons: list[str] = ()) -> str | None:
    """Why a sentence that only repeats another may not be dropped: it carries a value, a
    citation or a statement no other sentence does, it states the point where the story says it
    again (in another section; ``reasons``: why the pass flagged it), or it is its paragraph's
    only sentence."""
    pid, n = _place(sentence_id)
    para = paper.paragraph(pid)
    if para is None or len(para.sentences) < 2:
        return "a paragraph keeps at least one sentence"
    mine = dict(paper.sentences())[sentence_id]
    flagged = [craft.Issue(sentence_id, craft.CONSISTENCY, why) for why in reasons]
    if restates(mine, frame) and (
        not flagged or all(restated_elsewhere(i, mine, frame) for i in flagged)
    ):
        return "it states the point where the story says it again"
    rest = [s for sid, s in paper.sentences() if sid != sentence_id]
    keys = {k for s in rest for k, _ in token_keys(s.text)}
    cites = {k for s in rest for k in cite_keys(s.text)}
    told = {x for s in rest for x in s.statements}
    if {k for k, _ in token_keys(mine.text)} - keys or set(cite_keys(mine.text)) - cites:
        return "it prints a value or a citation no other sentence does"
    if set(mine.statements) - told:
        return "it carries a statement no other sentence does"
    return None


def loosened(paper: Paper, sentence_id: str, text: str) -> str | None:
    """Why a shorter sentence is not taken: cutting it lost a link from one sentence's end to
    the next one's opening (Schimel, 16.10: not every possible word is to be killed)."""
    pid, _ = _place(sentence_id)
    before = paper.paragraph(pid)
    after = _set(paper, sentence_id, text).paragraph(pid)
    if before is None or after is None:
        return None
    was = craft.stress_links([x.text for x in before.sentences])
    now = craft.stress_links([x.text for x in after.sentences])
    return "the cut lost the link to the sentence before or after" if now < was else None


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx)
    paper = latest_paper(ctx, "readback", "draft")
    before = measure(paper, frame)
    edits: list[dict] = []
    gaps: list[str] = []
    tree = tree_of(ctx)
    define = list(glossary(frame.evidence.pkg)["define"])
    faults = faults_of(ctx, frame)
    # Safe substitutions, by code: they cannot change what a sentence says.
    for sid, s in paper.sentences():
        if frame.trusted(s):
            continue
        new, changed = style.unwordy(s.text)
        new, more = craft.substitute(new)
        if (
            (changed or more)
            and same_meaning(s, new, frame) is None
            and broken_form(faults(paper), _set(paper, sid, new, split=False), faults) is None
        ):
            paper = _set(paper, sid, new, split=False)
            edits.append(
                {
                    "pass": craft.SENTENCE,
                    "sentence_id": sid,
                    "reasons": ["safe substitution"],
                    "before": s.text,
                    "after": new,
                    "kept": True,
                    "changed": changed + more,
                }
            )
    # The passes, from the whole to the word (13.1); the read-back was the first.
    undefined = set(before["undefined_abbreviations"])
    reports: dict[int, list[dict]] = {}
    main = frame.story.message if frame.story else None
    point = frame.statements.get(main) if main else None
    message = (point.approved_text or point.text) if point else ""
    cold: dict | None = None  # none to read in a paper with no main point: the screen asks
    for no in (craft.REVERSE_OUTLINE, craft.FLOW, craft.SENTENCE, craft.CONSISTENCY):
        issues = pass_issues(no, paper, frame, tree, define)
        if no == craft.SENTENCE:
            issues += abbreviation_issues(paper, frame, undefined)
        reports[no] = [i.__dict__ for i in issues]
        paper, done, left = revise_pass(ctx, no, paper, frame, issues, faults)
        edits += done
        gaps += left
    # The cold read (13.6): a reader who never saw the plan reads the parts readers skim.
    if message:
        read, left = ask(
            ctx,
            "cold-read",
            role="review",
            system=COLD_READ,
            task={"kind": "cold_read", "paper": cold_view(paper, frame)},
            schema=ColdRead,
            check=lambda o, final: (
                (
                    ["the paraphrase holds at most five sentences"]
                    if len(style.split_sentences(o.paraphrase)) > 5
                    else []
                )
                + one_sentence_problems("main_point", o.main_point)
            ),
        )
        gaps += [f"cold read: {p}" for p in left]
        missed = cold_read_problems(read, frame, message)
        cold = {"paraphrase": read.paraphrase, "main_point": read.main_point, "missed": missed}
        if missed:
            # Back to the reverse outline, once: the sentences that frame the paper.
            framing = framing_sentences(paper)
            issues = [
                craft.Issue(
                    sid,
                    craft.REVERSE_OUTLINE,
                    "a reader who saw only the Introduction, "
                    "the first paragraphs and the Conclusion missed: " + "; ".join(missed),
                )
                for sid in framing
            ]
            paper, done, left = revise_pass(
                ctx, craft.REVERSE_OUTLINE, paper, frame, issues, faults
            )
            edits += done
            gaps += left
    view, missing = outline_findings(paper, frame)
    after = measure(paper, frame)
    contracts = planned_paragraphs(ctx)
    exceptions = list(missing) + [
        f"{s['section_id']} has {s['words']} words; the profile expects {s['budget'][0]}-"
        f"{s['budget'][1]}"
        for s in after["sections"]
        if not s["fits"]
    ]
    discussion = [p for p in contracts if p["section_id"] == "discussion"]
    if discussion and not any(
        "comparison" in p["moves"] and any(sp["cites"] for sp in p["sentences"]) for p in discussion
    ):
        exceptions.append("the Discussion makes no comparison with prior work")
    if after["undefined_abbreviations"]:
        exceptions.append(
            "abbreviations used before they are defined: "
            + ", ".join(after["undefined_abbreviations"])
        )
    for concept, names in after["readability"]["term_variants"].items():
        exceptions.append(f"{concept} is named {len(names)} ways: {', '.join(names)}")
    if tree is not None:
        # Each hypothesis's group of paragraphs, as written, keeps a term of its own (13.4, item 6).
        exceptions += group_term_problems(
            tree,
            {k: v.approved_text or v.text for k, v in frame.statements.items()},
            frame.terms,
            frame.key_terms,
            written={p.paragraph_id: p.text for s in paper.sections for p in s.paragraphs},
        )
    for no in (craft.REVERSE_OUTLINE, craft.FLOW, craft.SENTENCE, craft.CONSISTENCY):
        current = dict(paper.sentences())
        still = [i for i in pass_issues(no, paper, frame, tree, define) if i.sentence_id in current]
        reports[no] = {"found": reports[no], "left": [i.__dict__ for i in still]}
    md = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        polish=frame.polish,
    )
    kept = sum(e["kept"] for e in edits)
    stage_event(
        ctx,
        "journal_fit",
        {
            "edits": kept,
            "reverted": len(edits) - kept,
            "exceptions": len(exceptions),
            "words": after["words"],
        },
        summary=f"{kept} edits kept over four revision passes, {len(edits) - kept} undone; "
        f"{len(exceptions)} exceptions listed",
    )
    return StepResult(
        outputs={
            FIT_REPORT: {
                "profile": frame.profile.profile_id,
                "before": before,
                "after": after,
                "edits": edits,
                "passes": {craft.PASS_NAMES[k]: v for k, v in reports.items()},
                "reverse_outline": view,
                "cold_read": cold,
                "exceptions": exceptions,
            },
            ADAPTED_DRAFT: md,
            PAPER_JSON: paper.model_dump(mode="json"),
        },
        gaps=gaps,
    )


def abbreviation_issues(paper: Paper, frame: Frame, undefined: set[str]) -> list[craft.Issue]:
    """An abbreviation used before it is defined, at its first use; and one defined again after
    the body defined it, where it is written alone (the abstract defines its own)."""
    out = []
    first_defined: dict[str, str] = {}
    for sid, s in paper.sentences():
        for abbr in DEFINED_ABBREV.findall(style.plain(s.text)):
            if abbr not in first_defined:
                first_defined[abbr] = sid
            elif not frame.trusted(s):
                out.append(
                    craft.Issue(
                        sid,
                        craft.SENTENCE,
                        f"“{abbr}” is defined again: {first_defined[abbr]} defined it; write "
                        f"{abbr} alone",
                    )
                )
    left = set(undefined)
    for sid, s in paper.sentences():
        if frame.trusted(s):
            continue
        first = [a for a in left if a in style.ABBREV.findall(style.plain(s.text))]
        if first:
            out.append(
                craft.Issue(
                    sid,
                    craft.SENTENCE,
                    "define at first use as “long form (ABBR)”: "
                    + ", ".join(f"{a} = {frame.abbreviations[a]}" for a in first),
                )
            )
            left -= set(first)
    return out


def framing_sentences(paper: Paper) -> list[str]:
    """The sentences a cold reader leans on: the Introduction's last and the Conclusion's
    first."""
    out = []
    intro, conclusion = paper.section("introduction"), paper.section("conclusion")
    if intro and intro.paragraphs and intro.paragraphs[-1].sentences:
        p = intro.paragraphs[-1]
        out.append(f"{p.paragraph_id}.s{len(p.sentences)}")
    if conclusion and conclusion.paragraphs and conclusion.paragraphs[0].sentences:
        out.append(f"{conclusion.paragraphs[0].paragraph_id}.s1")
    return out


def _place(sentence_id: str) -> tuple[str, int]:
    pid, _, n = sentence_id.rpartition(".s")
    return pid, int(n) if n.isdigit() else 0


def _set(paper: Paper, sentence_id: str, text: str, *, split: bool = True) -> Paper:
    pid, n = sentence_id.rsplit(".s", 1)
    para = paper.paragraph(pid)
    if para is None:
        return paper
    sentences = list(para.sentences)
    i = int(n) - 1
    # A long sentence the edit split becomes as many items, each with the role and statements
    # of the one it came from: the verifier checks one sentence an item.
    parts = style.split_sentences(text) if split else [text]
    sentences[i : i + 1] = [sentences[i].model_copy(update={"text": part}) for part in parts]
    return paper.replace_paragraph(para.model_copy(update={"sentences": sentences}))
