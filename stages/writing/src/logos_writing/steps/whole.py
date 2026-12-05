"""The whole paper read once, as a reader reads it, before its title and abstract are written.

The rules of a section see words and labels, and each section is written apart: a sentence can
pass them all and still say what the study does not, or say again what the paper has said. So an
independent reader goes through the finished body against a list of faults taken from the books
the writing follows. A sentence that adds nothing is cut, by code; one that says again what
another says but alone carries what the paper must say is merged with it, and any other fault
goes back to the writer of the paragraph, under the paragraph's contract. A change that leaves a
hard rule broken is not taken. The verifier then rewrites or drops what still does not follow,
so the abstract sums up the text that stands.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from typing import Literal

from logos_engine import RunContext
from pydantic import BaseModel, Field

from logos_writing import craft
from logos_writing.edits import SENTENCE_NO, Faults, broken_form
from logos_writing.paper import (
    SAID_AGAIN,
    STORY_ROLES,
    DraftParagraph,
    Frame,
    Paper,
    ParagraphContract,
    SectionDraft,
    Sentence,
    draft_problems,
    paragraph_problems,
    said_elsewhere,
)
from logos_writing.prompts import WHOLE_READ
from logos_writing.revision import rebound, reconcile
from logos_writing.steps.common import (
    ask,
    brief,
    case_of,
    ledger_lines,
    out_of_time,
    side_by_side,
    statements_brief,
)
from logos_writing.steps.guard import faults_of
from logos_writing.steps.readback import contracts_of, rewrite
from logos_writing.steps.reader import edit_for_reader
from logos_writing.synthesis import brief as synthesis_brief
from logos_writing.tokens import cite_keys, render, token_keys
from logos_writing.verify import verify_paper

#: How many times the paper is read, at most: the readings before the last mend what they find,
#: and the last mends only what the readings after it read again (``LAST_READ``). The reading
#: stops when the reader finds nothing, or when nothing it found could be mended.
WHOLE_ROUNDS = 4
#: The file that records what the reader found and what became of it.
WHOLE_READ_JSON = "WholeRead.json"
#: What a paragraph cannot lose without its point or its plan: its opening, its comparison with
#: prior studies, and the sentences of the paper's story.
NEVER_CUT = ("topic", "comparison", "placeholder", *STORY_ROLES)
#: The faults that say what the study does not: a sentence with one is rewritten whatever action
#: the reader chose. A fault of style is rewritten when the reader asks for it: a paper that keeps
#: a fault its reader found is not finished, and a rewrite that breaks a rule is not taken.
REWRITTEN = ("false_link", "misdescribes", "circular", "promises")
#: The faults the last reading still has rewritten: those of ``REWRITTEN``, and a thing said
#: twice, which the reading for what is said twice and the verifier read again after it.
LAST_READ = (*REWRITTEN, "restates", "doubled")

SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "−": "-", "–": "-", "—": "-"})

Fault = Literal[
    "false_link",
    "misdescribes",
    "circular",
    "restates",
    "over_hedged",
    "undefined",
    "metadiscourse",
    "no_stance",
    "promises",
    "doubled",
    "garbled",
    "unread",
    "alike",
]


class Finding(BaseModel):
    sentence_id: str
    fault: Fault
    words: str = Field(min_length=1, description="The words at fault, copied from the sentence")
    why: str = Field(
        min_length=1, description="What is wrong and what the right sentence must say instead"
    )
    action: Literal["cut", "rewrite", "note"]


class WholeRead(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(SAME)).strip().casefold()


def _reads(text: str, frame: Frame) -> str:
    """A sentence as the reader of the paper sees it."""
    labels = {k: k for k in frame.labels}
    return render(text, frame.ledger, labels, lambda keys: "(" + "; ".join(keys) + ")")


def reading(paper: Paper, frame: Frame) -> str:
    """The body as a reader sees it: each sentence the model wrote with its id, each sentence
    code wrote marked as fixed."""
    lines: list[str] = []
    for sec in paper.sections:
        lines += [f"## {sec.heading}", ""]
        for p in sec.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                tag = "[fixed]" if frame.trusted(s) else f"<{p.paragraph_id}.s{n}>"
                lines.append(f"{tag} {_reads(s.text, frame)}")
            lines.append("")
    return "\n".join(lines)


#: The kinds of statement whose point one paragraph of the paper makes: a limit, a reader's
#: objection with its answer, a note on what the record shows. The story recalls a claim where
#: its place asks for it; it never says one of these twice.
IDEAS = ("limitation", "acknowledgment", "note")


def idea_map(paper: Paper, frame: Frame) -> list[dict]:
    """Each limit, objection and note the body carries, with the paragraphs whose sentences carry
    it: the reader holds every other sentence that says its point to having said it twice."""
    homes: dict[str, list[str]] = {}
    for sid, s in paper.sentences():
        for x in s.statements:
            homes.setdefault(x, [])
            pid = sid.rsplit(".s", 1)[0]
            if pid not in homes[x]:
                homes[x].append(pid)
    statements = getattr(frame, "statements", None) or {}
    return [
        {
            "statement_id": x,
            "says": _reads(statements[x].approved_text or statements[x].text, frame),
            "said_in": where,
        }
        for x, where in homes.items()
        if x in statements and statements[x].type in IDEAS
    ]


def read_problems(out: WholeRead, paper: Paper, frame: Frame) -> list[str]:
    """What makes the reader's answer unusable: a sentence that is not the model's, words the
    sentence does not hold."""
    sentences = dict(paper.sentences())
    problems = []
    for f in out.findings:
        s = sentences.get(f.sentence_id)
        if s is None:
            problems.append(f"{f.sentence_id}: no such sentence; use the id given before it")
        elif frame.trusted(s):
            problems.append(f"{f.sentence_id}: written by code from the record; do not report it")
        elif _norm(f.words) not in _norm(_reads(s.text, frame)):
            problems.append(f"{f.sentence_id}: copy the words at fault from the sentence itself")
    return problems


def can_cut(para: DraftParagraph, index: int, frame: Frame) -> bool:
    """A sentence can go when the paragraph keeps its point and everything only it carries: a
    statement, a value, a citation."""
    s = para.sentences[index]
    others = [x for i, x in enumerate(para.sentences) if i != index]
    # A source is compared once: a second comparison with the same sources, which the reader
    # finds says again what the first says, leaves the comparison made.
    compared = (
        s.role == "comparison"
        and bool(cite_keys(s.text))
        and any(
            o.role == "comparison" and set(cite_keys(s.text)) <= set(cite_keys(o.text))
            for o in others
        )
    )
    if index == 0 or frame.trusted(s) or (s.role in NEVER_CUT and not compared):
        return False
    kept_statements = {x for o in others for x in o.statements}
    if any(x not in kept_statements for x in s.statements):
        return False
    kept_values = {k for o in others for k, _ in token_keys(o.text)}
    if any(
        k not in kept_values for k, _ in token_keys(s.text) if not k.startswith(("fig:", "tab:"))
    ):
        return False
    kept_cites = {k for o in others for k in cite_keys(o.text)}
    return all(k in kept_cites for k in cite_keys(s.text))


def without_cut(
    contract: ParagraphContract | None, para: DraftParagraph, cuts: set[int]
) -> ParagraphContract | None:
    """The paragraph's contract without the plans of the sentences cut: each cut sentence takes
    the plan in its place when the paragraph is written as planned, else the first plan of its
    role and statements, else the last plan that carries no statement."""
    if contract is None or not cuts:
        return contract
    plans = list(contract.sentences)
    if len(plans) == len(para.sentences):
        kept = [plan for i, plan in enumerate(plans) if i not in cuts]
    else:
        kept = plans
        for i in sorted(cuts):
            s = para.sentences[i]
            same = next(
                (
                    plan
                    for plan in kept
                    if plan.role == s.role and set(plan.statements) == set(s.statements)
                ),
                None,
            )
            bare = [plan for plan in kept if not plan.statements]
            gone = same or (bare[-1] if bare else None)
            if gone is not None:
                kept = [plan for plan in kept if plan is not gone]
    return contract.model_copy(update={"sentences": kept or plans[:1]})


def _counted(problems: list[str]) -> Counter:
    return Counter(SENTENCE_NO.sub("", p) for p in problems)


def _section_faults(
    paper: Paper, pid: str, contracts: dict[str, ParagraphContract], frame: Frame
) -> Counter:
    """The faults the rules of a section find in the section that holds paragraph ``pid``:
    what a section's own check holds its draft to, across its paragraphs (a first sentence that
    points back to nothing, a scope that names nothing said before it, a hypothesis named before
    its label)."""
    section_id = pid.rsplit("-", 1)[0]
    section = paper.section(section_id)
    if section is None or not section.paragraphs:
        return Counter()
    planned = [c for k, c in contracts.items() if k.rsplit("-", 1)[0] == section_id]
    return _counted(draft_problems(SectionDraft(paragraphs=section.paragraphs), planned, frame))


def broken(
    paper: Paper,
    placed: Paper,
    pid: str,
    contracts: dict[str, ParagraphContract],
    frame: Frame,
    faults: Faults,
    contract: ParagraphContract | None = None,
) -> str | None:
    """Why a change to paragraph ``pid`` is not taken: a fault the rules of its section find
    that they did not find before, or one the checks of the paper find (``broken_form``).
    ``contract``: the paragraph's contract after the change, when a cut shrank it."""
    after = contracts if contract is None else {**contracts, pid: contract}
    new = _section_faults(placed, pid, after, frame) - _section_faults(paper, pid, contracts, frame)
    if new:
        return f"the section would have a fault it did not have: {next(iter(new))}"
    return broken_form(faults(paper), placed, faults)


#: What the writer does with a sentence that says again what another says but alone carries a
#: statement, a value or a citation: the two become one sentence, so the paper says it once
#: and keeps what it must say.
MERGE = (
    "Merge it with the sentence it says again: one sentence keeps everything the two carry, each "
    "statement, value, verdict and citation, said once."
)


#: What the writer does with a sentence the reader would cut that cannot lose its place: the
#: words at fault go, and the sentence keeps what only it carries.
WITHOUT = "Rewrite it without the words at fault, keeping what only it carries."


def told(f: Finding, merged: bool = False, kept: bool = False) -> str:
    """A finding as the writer of the paragraph is told it. ``merged``: a sentence that says
    again what another says but cannot be cut, as it alone carries what the paper must say;
    ``kept``: any other sentence the reader would cut that cannot lose its place."""
    what = (
        MERGE
        if merged
        else WITHOUT
        if kept
        else "Cut this sentence."
        if f.action == "cut"
        else "Rewrite it."
    )
    return f"{f.sentence_id} ({f.fault}): “{f.words}”: {f.why} {what}"


def _index(f: Finding) -> int:
    return int(f.sentence_id.rsplit(".s", 1)[1]) - 1


def owed_in_limits(f: Finding, para: DraftParagraph, frame: Frame) -> bool:
    """Whether a reader's "restates" on a Limitations sentence asks it to drop what the section
    owes (WR-1905): the check that answers its threat, named in words (a limitation whose
    statement holds the check's keys: "the course-level interval stayed above zero"), or, last in
    the paragraph, what of the claim still stands under that threat. A reader of the stored run
    took both for the Results said again and rewrote them away, and the paragraph was left with
    the threat and no answer."""
    if f.fault != "restates" or not f.sentence_id.startswith("limitations-"):
        return False
    n = _index(f)
    if not 0 <= n < len(para.sentences):
        return False
    s = para.sentences[n]
    statements = getattr(frame, "statements", None) or {}
    checked = any(
        getattr(statements.get(x), "type", None) == "limitation" and statements[x].keys
        for x in s.statements
    )
    story = getattr(frame, "story", None)
    message = getattr(story, "message", None)
    stands = n == len(para.sentences) - 1 and bool(message) and message in s.statements
    return checked or stands


def mend(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    findings: list[Finding],
    faults: Faults,
    round_no: int,
    rewrite_ok: bool = True,
) -> tuple[Paper, list[dict]]:
    """The paper with each paragraph's findings resolved where that breaks nothing. Each entry of
    the record says what was done to one paragraph, and what was left if it could not be.
    ``rewrite_ok``: False on the last reading, which no reader follows: a sentence rewritten
    there for its style would stand unread, so that reading only cuts it, and what it cannot cut
    is noted; what says what the study does not, or says a thing twice, is still rewritten, as
    the verifier and the reading for what is said twice read it after."""
    contracts = contracts_of(ctx)
    extra = _extra(frame)
    by_paragraph: dict[str, list[Finding]] = {}
    for f in findings:
        by_paragraph.setdefault(f.sentence_id.rsplit(".s", 1)[0], []).append(f)
    record: list[dict] = []
    for pid, found in by_paragraph.items():
        ctx.checkpoint()
        para = paper.paragraph(pid)
        if para is None:
            continue
        contract = contracts.get(pid)
        entry: dict = {"paragraph_id": pid, "findings": [f.model_dump() for f in found]}
        found = [f for f in found if not owed_in_limits(f, para, frame)]
        if not found:
            record.append({**entry, "done": "noted"})
            continue
        cuttable = {
            f.sentence_id
            for f in found
            if f.action == "cut"
            and 0 <= _index(f) < len(para.sentences)
            and can_cut(para, _index(f), frame)
        }
        # A sentence that says again what another says, but alone carries what the paper must
        # say, is merged with it: a thing said twice is a fault of the text. Any other sentence
        # the reader would cut that cannot lose its place loses the words at fault. Only what
        # needs a fact the paper does not hold stays, told to the authors.
        merged = {
            f.sentence_id
            for f in found
            if f.fault == "restates" and f.action == "cut" and f.sentence_id not in cuttable
        }
        kept = {
            f.sentence_id
            for f in found
            if f.action == "cut" and f.sentence_id not in cuttable | merged
        }
        found = [f for f in found if f.fault in REWRITTEN or f.action in ("rewrite", "cut")]
        if not found:
            record.append({**entry, "done": "noted"})
            continue
        if not rewrite_ok:
            # What says what the study does not, or says a thing twice, is still rewritten: the
            # verifier and the reading for what is said twice read every sentence after the
            # reader. Any other fault of style is only cut, or noted.
            found = [f for f in found if f.fault in LAST_READ or f.sentence_id in cuttable]
            if not found:
                record.append({**entry, "done": "noted"})
                continue
        cuts = {_index(f) for f in found if f.sentence_id in cuttable}
        broke: list[str] = []
        if len(cuts) == len(found):
            cut = para.model_copy(
                update={"sentences": [s for i, s in enumerate(para.sentences) if i not in cuts]}
            )
            # The cut wins over the plan: the paragraph's contract loses the sentences cut, so
            # "write each sentence the contract plans" never keeps a sentence the reader cut.
            # What the paper must keep (one sentence is no paragraph, a statement only the cut
            # sentence carried) is still held by the checks of the paper.
            shrunk = without_cut(contract, para, cuts)
            new = _counted(paragraph_problems(cut, shrunk, frame)) - _counted(
                paragraph_problems(para, contract, frame)
            )
            placed = paper.replace_paragraph(cut)
            why = None if new else broken(paper, placed, pid, contracts, frame, faults, shrunk)
            if not new and why is None:
                paper = placed
                record.append({**entry, "done": "cut"})
                continue
            # The writer is told what the cut alone would break, so the rewrite says the
            # paragraph's things once without breaking it.
            broke = [
                f"Cutting {sorted(f.sentence_id for f in found)} alone breaks this, so keep it "
                f"whole while saying each thing once: {x}"
                for x in (list(new) or [why])
            ]
        if not rewrite_ok and not any(f.fault in LAST_READ for f in found):
            record.append({**entry, "done": "noted"})
            continue
        written, left = rewrite(
            ctx,
            para,
            contract,
            [told(f, f.sentence_id in merged, f.sentence_id in kept) for f in found] + broke,
            frame,
            f"whole-{round_no}-{pid}",
            extra=extra,
            paper=paper,
            guard=lambda p, paper=paper, pid=pid: broken(
                paper, paper.replace_paragraph(p), pid, contracts, frame, faults
            ),
        )
        placed = paper.replace_paragraph(written)
        why = left[0] if left else broken(paper, placed, pid, contracts, frame, faults)
        if why is not None and frame.synthesis is not None:
            # A rewrite refused only for parting with the plan is read against the source: when
            # the source's own sentence shows the plan wrong, the plan gives way and the rewrite
            # is read again against it (the record stands above the plan).
            before = frame.synthesis
            revision = reconcile(ask, ctx, frame, why, pid, round_no)
            if revision is not None:
                frame.plan_revisions.append(revision.as_json())
                entry["plan_revision"] = revision.as_json()
                paper = rebound(paper, before, frame.synthesis, frame.card_keys)
                placed = rebound(placed, before, frame.synthesis, frame.card_keys)
                why = broken(paper, placed, pid, contracts, frame, faults)
        if why is None:
            paper = placed
            record.append({**entry, "done": "rewritten"})
        else:
            record.append({**entry, "done": "kept", "left": why})
    return paper, record


#: How many sentences the reading for what is said twice may mend, at most, one at a time.
TWICE_MENDS = 24
#: How many times the writer of one paragraph is asked to say a repeated thing once.
TWICE_REWRITES = 2
#: The kinds of statement the story says again by plan, each where its place asks for it: a
#: finding's result and verdict (in the Results, then in the Discussion's answer and in the
#: Conclusion's verdicts), and a conclusion (the Introduction's point, the Discussion's opening,
#: the Conclusion). Any other statement said again is said twice.
RECALLED = ("finding", "conclusion")
#: What a sentence that recalls a finding or a conclusion may say again: the claim itself, and
#: the hypothesis or question it answers.
ANSWERED = (*RECALLED, "hypothesis", "question")
#: What the writer does with a sentence that says again what a sentence of another paragraph
#: says, when it cannot go: it keeps what is new and points back to the rest.
REFER = (
    "Keep only what is new in it and refer back to the earlier sentence in a few words; keep "
    "each statement, value, verdict and citation it carries."
)


#: What the writer does with a sentence on a source that says again what an earlier sentence
#: said of it: only what that source adds stays. Told to refer back, the writer made the source
#: build on itself ("Building on their report that …, Martins et al. (2023) identified …").
SOURCE_AGAIN = (
    "Keep only what this source reports that the earlier sentence does not say, with its "
    "citation, and say nothing of the earlier sentence or of the source's earlier finding; if it "
    "adds nothing, keep the sentence's other statements and citations without the repeated part."
)


def _printed(text: str) -> set[str]:
    """The record values a sentence prints, each by its id: ``{{A1.ci}}`` prints A1. A figure or
    table mark points at an exhibit and prints no value."""
    return {k.split(".", 1)[0] for k, _ in token_keys(text) if not k.startswith(("fig:", "tab:"))}


def _section(sentence_id: str) -> str:
    return sentence_id.split("-", 1)[0]


def recalled(sid: str, s: Sentence, tid: str, twin: Sentence, frame: Frame) -> bool:
    """Whether a sentence the paper's check finds says again what ``twin`` said is no repeat: it
    prints a value the twin does not (a result of its own, reported in the same form as
    another), it states a finding or conclusion other than the twin's, or, in another section,
    it says a finding or conclusion where the story recalls it by plan (with the question it
    answers, or alone), and the twin says nothing but a claim or the hypothesis or question it
    answers. A sentence that says again a
    limitation, a doubt or an implication is said twice."""
    if _printed(s.text) - _printed(twin.text):
        return True
    statements = getattr(frame, "statements", None) or {}

    def kinds(x: Sentence) -> list[str | None]:
        return [getattr(statements.get(k), "type", None) for k in x.statements]

    def claims(x: Sentence) -> set[str]:
        return {k for k in x.statements if getattr(statements.get(k), "type", None) in RECALLED}

    if claims(s) and claims(twin) and not claims(s) & claims(twin):
        return True  # two claims, each stated in the same form
    # The Discussion opens on the answer to the question: a sentence that carries the question
    # with the claim that answers it recalls the claim by plan, as one that carries the claim
    # alone does.
    mine = kinds(s)
    return (
        _section(sid) != _section(tid)
        and any(k in RECALLED for k in mine)
        and all(k in ANSWERED for k in mine)
        and all(k in ANSWERED for k in kinds(twin))
    )


def twins(sid: str, sentences: list[tuple[str, Sentence]], frame: Frame) -> list[str]:
    """The earlier sentences ``sid`` says again, each as the paper's check pairs the two."""
    mine = dict(sentences)[sid]
    out = []
    for oid, o in sentences:
        if oid == sid:
            break
        pair = [(oid, o.text, frame.trusted(o)), (sid, mine.text, frame.trusted(mine))]
        if any(i.sentence_id == sid and SAID_AGAIN.match(i.why) for i in craft.near_repeats(pair)):
            out.append(oid)
    return out


def repeats(paper: Paper, frame: Frame) -> list[tuple[craft.Issue, str]]:
    """Each sentence that says again what another said, with the sentence it says again (empty
    when the check names none), less those that are no repeat (``recalled``): a sentence is a
    repeat when it says again what any earlier one said, not only the first the check finds."""
    sentences = paper.sentences()
    told = dict(sentences)
    out = []
    for i in craft.near_repeats([(sid, s.text, frame.trusted(s)) for sid, s in sentences]):
        if not SAID_AGAIN.match(i.why):
            out.append((i, ""))
            continue
        left = [
            t
            for t in twins(i.sentence_id, sentences, frame)
            if not recalled(i.sentence_id, told[i.sentence_id], t, told[t], frame)
        ]
        if left:
            why = (
                f"says again what {left[0]} said: keep only what is new here, or refer back to "
                "it in a few words"
            )
            out.append((craft.Issue(i.sentence_id, i.pass_no, why, i.policy), left[0]))
    # The point of a limit, an objection or a note another paragraph makes, said again here in
    # other words: each is made in one paragraph.
    found = {i.sentence_id for i, _ in out}
    for sid, x, home in said_elsewhere(sentences, frame):
        if sid in found:
            continue
        twin = next(
            (o for o, s in sentences if o.rsplit(".s", 1)[0] == home and x in s.statements), ""
        )
        why = (
            f"says again the point of {x}, which {home} makes: keep only what is new here, or "
            "refer back to it in a few words"
        )
        out.append((craft.Issue(sid, craft.CONSISTENCY, why), twin))
    return out


def _extra(frame: Frame) -> dict:
    """What the writer of a paragraph is given besides its contract: the comparisons with prior
    studies, when the paper makes them."""
    if not getattr(frame, "synthesis", None):
        return {}
    return {
        "synthesis": synthesis_brief(
            frame.synthesis, frame.atoms, frame.card_keys, frame.statements
        )
    }


def said_twice(
    ctx: RunContext, frame: Frame, paper: Paper, faults: Faults, rewrite_ok: bool = True
) -> tuple[Paper, list[dict], list[str]]:
    """The body with each later sentence that says again what an earlier one said, in its words
    or nearly (their content words, as the paper's consistency check counts them), cut where
    the paragraph keeps everything only it carries and the paper breaks no rule it kept; one
    that cannot go is given back to the writer of its paragraph, to say the thing once, and
    stays open only when no rewrite keeps the paper's rules. A sentence that is no repeat
    (``recalled``) is left alone. Code's own sentences are never cut, nor taken for each other.
    ``rewrite_ok``: False when no reading follows, so a rewrite would stand unread: a repeat is
    then only cut, or left open. Returns the paper, what was done to each, and the gaps."""
    contracts = contracts_of(ctx)
    done: list[dict] = []
    tried: set[tuple[str, str]] = set()
    asked: Counter = Counter()

    def untried() -> list[tuple[craft.Issue, str]]:
        sentences = dict(paper.sentences())
        return [
            (i, t)
            for i, t in repeats(paper, frame)
            if (i.sentence_id, sentences[i.sentence_id].text) not in tried
        ]

    mends = 0
    while mends < TWICE_MENDS:
        issues = untried()
        if not issues:
            break
        # The repeats of one round are in paragraphs no other repeat of the round touches, as
        # its own or as the paragraph of the earlier sentence: their rewrites read the same paper
        # and run at once (v144: seven paragraphs mended one after another, twenty minutes), and
        # each is placed and held to the paper's rules on the paper as it then stands.
        batch: list[tuple[craft.Issue, str]] = []
        involved: set[str] = set()
        for issue, tid in issues:
            near = {issue.sentence_id.rsplit(".s", 1)[0]}
            if tid:
                near.add(tid.rsplit(".s", 1)[0])
            if near & involved:
                continue
            involved |= near
            batch.append((issue, tid))
            if mends + len(batch) >= TWICE_MENDS:
                break
        writes: list[tuple[dict, str, Callable[[], tuple]]] = []
        for issue, tid in batch:
            mends += 1
            n = mends
            sentences = dict(paper.sentences())
            sid = issue.sentence_id
            text = sentences[sid].text
            tried.add((sid, text))
            pid, index = sid.rsplit(".s", 1)[0], int(sid.rsplit(".s", 1)[1]) - 1
            para = paper.paragraph(pid)
            contract = contracts.get(pid)
            entry = {"sentence_id": sid, "text": text, "why": issue.why}
            if para is not None and can_cut(para, index, frame):
                cut = para.model_copy(
                    update={"sentences": [x for i, x in enumerate(para.sentences) if i != index]}
                )
                shrunk = without_cut(contract, para, {index})
                new = _counted(paragraph_problems(cut, shrunk, frame)) - _counted(
                    paragraph_problems(para, contract, frame)
                )
                placed = paper.replace_paragraph(cut)
                if not new and broken(paper, placed, pid, contracts, frame, faults, shrunk) is None:
                    paper = placed
                    done.append({**entry, "done": "cut"})
                    continue
            if not (rewrite_ok and para is not None and asked[pid] < TWICE_REWRITES):
                done.append({**entry, "done": "kept"})
                continue
            asked[pid] += 1
            earlier = (
                f" The earlier sentence, {tid}: “{_reads(sentences[tid].text, frame)}”."
                if tid
                else ""
            )
            # Code's sentence stays as the record words it: the writer's loses what it says.
            what = (
                WITHOUT
                if issue.why.startswith(craft.CODE_SAYS_IT)
                else SOURCE_AGAIN
                if cite_keys(sentences[sid].text)
                else REFER
                if tid and tid.rsplit(".s", 1)[0] != pid
                else MERGE
            )
            told = [f"{sid}: “{_reads(text, frame)}”: it {issue.why}.{earlier} {what}"]
            writes.append(
                (
                    entry,
                    pid,
                    lambda para=para, contract=contract, told=told, n=n, pid=pid, at=paper: rewrite(
                        ctx,
                        para,
                        contract,
                        told,
                        frame,
                        f"twice-{n}-{pid}",
                        extra=_extra(frame),
                        paper=at,
                        guard=lambda p, at=at, pid=pid: broken(
                            at, at.replace_paragraph(p), pid, contracts, frame, faults
                        ),
                    ),
                )
            )
        if not writes:
            continue
        ctx.checkpoint()
        for (entry, pid, _), (written, left) in zip(
            writes, side_by_side(ctx, [job for _, _, job in writes]), strict=True
        ):
            placed = paper.replace_paragraph(written)
            why = left[0] if left else broken(paper, placed, pid, contracts, frame, faults)
            if why is None:
                paper = placed
                done.append({**entry, "done": "rewritten"})
                continue
            entry["left"] = why
            done.append({**entry, "done": "kept"})
    if mends >= TWICE_MENDS and untried():
        # The reading stopped at its limit: what it did not reach is open, never silent.
        sentences = dict(paper.sentences())
        done += [
            {
                "sentence_id": i.sentence_id,
                "text": sentences[i.sentence_id].text,
                "why": i.why,
                "done": "kept",
            }
            for i, _ in untried()
        ]
    still = {s.text for _, s in paper.sentences()}
    gaps = [
        f"said twice: {d['sentence_id']}: {d['why']}"
        for d in done
        if d["done"] == "kept" and d["text"] in still
    ]
    return paper, done, gaps


def settle(ctx: RunContext, frame: Frame, paper: Paper) -> tuple[Paper, dict, list[str]]:
    """The body after the reader and the verifier, what each did, and what is left open."""
    faults = faults_of(ctx, frame)
    rounds: list[list[dict]] = []
    gaps: list[str] = []
    for n in range(1, WHOLE_ROUNDS + 1):
        if n > 1 and out_of_time(ctx):
            break  # the paper was read once; it is not read again past the stage's time
        ctx.checkpoint()
        current = paper
        read, left = ask(
            ctx,
            f"whole-read-{n}",
            role=ctx.settings.verify_model_role,
            system=WHOLE_READ,
            task={
                "kind": "whole_read",
                "paper": reading(current, frame),
                "locked": statements_brief(frame.statements),
                "ideas": idea_map(current, frame),
                "ledger": ledger_lines(frame.evidence),
                **(
                    {
                        "comparisons": synthesis_brief(
                            frame.synthesis, frame.atoms, frame.card_keys, frame.statements
                        )
                    }
                    if frame.synthesis
                    else {}
                ),
            },
            schema=WholeRead,
            check=lambda out, final, current=current: read_problems(out, current, frame),
        )
        usable = [
            f for f in read.findings if not read_problems(WholeRead(findings=[f]), current, frame)
        ]
        gaps += [f"whole read: {p}" for p in left]
        if not usable:
            break
        paper, record = mend(ctx, frame, paper, usable, faults, n, rewrite_ok=n < WHOLE_ROUNDS)
        rounds.append(record)
        last = n == WHOLE_ROUNDS or not any(r["done"] in ("cut", "rewritten") for r in record)
        if last:
            # What the reader found and the paper still holds is shown to the researcher at the
            # PI's stop, never left silent.
            gaps += [
                f"whole read: {r['paragraph_id']}: {r['left']}" for r in record if r.get("left")
            ]
            gaps += [
                f"whole read: {f['sentence_id']} ({f['fault']}): “{f['words']}”: {f['why']}"
                for r in record
                if r["done"] == "noted"
                for f in r["findings"]
            ]
            break
    # The paragraphs are edited once for their reader, before the text is read for what it says
    # twice and by the verifier, so an edit is read like any sentence a model wrote.
    paper, edited = edit_for_reader(ctx, frame, paper, faults)
    # What the text says twice is said once before the verifier reads it, so a rewrite made for
    # it is read like any other.
    paper, twice, _ = said_twice(ctx, frame, paper, faults)
    paper, report = verify_paper(
        ctx,
        frame,
        paper,
        ask,
        case=brief(frame.evidence, case_of(ctx))["case"],
        rewrite=True,
        audit=False,
        keep_topics=True,
        faults=faults,
    )
    # The text as it now stands is read once more for what it says twice, in other words too:
    # a later sentence that only says again what an earlier one said goes when nothing is lost
    # with it; one that cannot go is open, as no reading follows a rewrite now.
    paper, last, open_twice = said_twice(ctx, frame, paper, faults, rewrite_ok=False)
    twice += last
    gaps += open_twice
    # The paper as it now stands is held to every hard rule, on the whole text: what still
    # breaks one is rewritten, a paragraph at a time, and read again by the verifier. What is
    # left goes to the researcher as a hard rule still failing, never kept as done (v128 kept
    # four faults the checks knew, since each change was only held to add none).
    paper, report, final, failing = final_gate(ctx, frame, paper, faults, report)
    gaps += failing
    # A sentence the verifier finds does not follow stays, failed, where dropping it would break
    # a rule of the paper: it is open, as an unverified one is.
    open_topics = [
        f"{sid}: {'; '.join(c['why'])}"
        for sid, c in report.checks.items()
        if c["check"] in ("pending", "failed")
    ]
    gaps += [f"verifier: {p}" for p in open_topics]
    return (
        paper,
        {
            "rounds": rounds,
            "reader_edit": edited,
            "said_twice": twice,
            "verifier": {
                "sentences": report.model_sentences,
                "dropped": [
                    {"sentence_id": sid, "why": c["why"], "text": c["text"]}
                    for sid, c in report.checks.items()
                    if c["check"] == "dropped"
                ],
                "kept_open": open_topics,
            },
            "final": final,
        },
        gaps,
    )


#: How many times the paper's last check sends a paragraph that still breaks a hard rule back
#: to its writer, each time read again by the verifier.
FINAL_ROUNDS = 2
#: A paragraph's id in a fault the paper's checks find.
PARAGRAPH = re.compile(r"\b([a-z_]+-\d+)\b")
#: What the writer of a paragraph the last check sends back is told first.
FINAL_NOTE = (
    "The finished paper still breaks these hard rules in this paragraph. Rewrite it so that none "
    "holds, saying only what its contract and the record give, and change nothing else."
)
#: The prefix of what the last check leaves: the researcher reads it as a hard rule failing.
FAILING = "hard rule still failing"


def located(paper: Paper, faults: Faults, report) -> dict[str, list[str]]:
    """What the paper still breaks, by the paragraph that holds it ("" for what no paragraph
    holds): every fault of the paper's checks, and every sentence the verifier finds does not
    follow from what it rests on."""
    out: dict[str, list[str]] = {}
    for problem in faults(paper):
        m = PARAGRAPH.search(problem)
        pid = m.group(1) if m and paper.paragraph(m.group(1)) is not None else ""
        out.setdefault(pid, []).append(problem)
    for sid, c in report.checks.items():
        pid = sid.rsplit(".s", 1)[0]
        if c["check"] != "failed" or paper.paragraph(pid) is None:
            continue
        out.setdefault(pid, []).append(
            f"{sid}: the verifier finds it does not follow from what it rests on "
            f"({'; '.join(c['why'])}): say only what its statements, values and sources give"
        )
    return out


def final_gate(ctx: RunContext, frame: Frame, paper: Paper, faults: Faults, report):
    """The paper held to every hard rule on its whole text (WR-2501): each paragraph that still
    breaks one is rewritten alone, told what it breaks; a rewrite is taken when it leaves the
    paper with fewer faults and none new, and the verifier reads the paper again after each
    round. Returns the paper, the verifier's last report, what was done to each paragraph, and
    what is left, as hard rules still failing."""
    contracts = contracts_of(ctx)
    extra = _extra(frame)
    record: list[dict] = []
    for n in range(1, FINAL_ROUNDS + 1):
        fixable = {pid: ps for pid, ps in located(paper, faults, report).items() if pid}
        if not fixable or out_of_time(ctx):
            break
        changed = False
        for pid, notes in fixable.items():
            ctx.checkpoint()
            para = paper.paragraph(pid)
            if para is None:
                continue
            before = faults(paper)
            written, left = rewrite(
                ctx,
                para,
                contracts.get(pid),
                [FINAL_NOTE, *notes],
                frame,
                f"final-{n}-{pid}",
                extra=extra,
                paper=paper,
                guard=lambda p, paper=paper, pid=pid: broken(
                    paper, paper.replace_paragraph(p), pid, contracts, frame, faults
                ),
            )
            placed = paper.replace_paragraph(written)
            why = left[0] if left else broken(paper, placed, pid, contracts, frame, faults)
            unread = any("the verifier finds" in x for x in notes)
            fewer = sum(faults(placed).values()) < sum(before.values())
            entry = {"round": n, "paragraph_id": pid, "problems": notes}
            if why is None and (fewer or unread):
                paper = placed
                changed = True
                record.append({**entry, "done": "rewritten"})
            else:
                record.append({**entry, "done": "kept", "left": why or "it removed no fault"})
        if not changed:
            break
        paper, report = verify_paper(
            ctx,
            frame,
            paper,
            ask,
            case=brief(frame.evidence, case_of(ctx))["case"],
            rewrite=True,
            audit=False,
            keep_topics=True,
            faults=faults,
        )
    left = located(paper, faults, report)
    return paper, report, record, [f"{FAILING}: {p}" for ps in left.values() for p in ps]
