"""The paragraphs the section writers wrote, edited once for their reader.

Each paragraph with a sentence a model wrote is read by an editor with the bank's rules of the
sentence, the word and the paragraph, all at once; an edit is kept when it carries what the
paragraph carried and breaks no rule that was not broken, as the paragraph enters the paper
(``reader_edit``). The edits are placed one at a time, each held again to the rules of its
section and of the paper as the paper then stands, so two edits never break together what
neither breaks alone. What is kept is read by the verifier like any sentence a model wrote."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext

from logos_writing.bank.guidance import LEVEL_ORDER, ordered
from logos_writing.edits import Faults
from logos_writing.free import mend_edit
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Paper,
    ParagraphContract,
    free_paragraph,
    paragraph_problems,
)
from logos_writing.reader_edit import (
    ANY,
    EditedParagraph,
    edited_paragraph,
    editor_task,
    form_problems,
    same,
    system_for,
)
from logos_writing.steps.bank_writing import _bank
from logos_writing.steps.common import ask, glossary, side_by_side
from logos_writing.steps.readback import as_code_wrote, contracts_of
from logos_writing.tokens import TOKEN, render
from logos_writing.verbalize import HELD

#: The levels of a bank rule an edit of one paragraph can follow: those below the section.
LEVELS = LEVEL_ORDER[: LEVEL_ORDER.index("section")]
#: The file that records what the editor did with each paragraph.
READER_EDIT_JSON = "ReaderEdit.json"


def reader_rules(ctx: RunContext) -> list[dict[str, Any]]:
    """The bank's rules an edit of one paragraph can follow: those of the sentence, the word and
    the paragraph that hold in any section, each with how it is used (an approved rule, a draft
    whose source was checked as a suggestion; an unverified draft is left out)."""
    got = _bank(ctx)
    if got is None:
        return []
    bank, _ = got
    return ordered(
        bank,
        [
            r
            for r in bank.entries("rules")
            if r.get("level") in LEVELS and ANY in (r.get("sections") or [])
        ],
    )


def section_rules(ctx: RunContext, section_id: str) -> list[dict[str, Any]]:
    """The bank's rules of the sentence, the word and the paragraph that hold in ``section_id``,
    or in any section, used as ``reader_rules`` uses them: what a writer of that section's prose
    follows (the person an act of design is said in, for one)."""
    got = _bank(ctx)
    if got is None:
        return []
    bank, _ = got
    return ordered(
        bank,
        [
            r
            for r in bank.entries("rules")
            if r.get("level") in LEVELS and ({section_id, ANY} & set(r.get("sections") or []))
        ],
    )


def _reads(text: str, frame: Frame) -> str:
    # A mark the ledger does not hold stays as written, as ``free.reads`` keeps it: the checks
    # report it, and an abstract still under repair is read here too.
    labels = {k: k for k in frame.labels} | {
        m[1]: m[0] for m in TOKEN.finditer(text) if m[1] not in frame.ledger
    }
    return render(text, frame.ledger, labels, lambda keys: "(" + "; ".join(keys) + ")")


def _marks(paragraph: DraftParagraph, frame: Frame) -> dict[str, str]:
    """What each mark of the paragraph prints, so the words around it fit it."""
    return {
        mark: _reads(mark, frame)
        for mark in dict.fromkeys(HELD.findall(paragraph.text))
        if mark.startswith("{{")
    }


def section_reading(paper: Paper, section_id: str, pid: str, frame: Frame) -> str:
    """The section as its reader sees it, the paragraph under edit marked."""
    section = paper.section(section_id)
    lines: list[str] = []
    for p in section.paragraphs if section else []:
        text = " ".join(_reads(s.text, frame) for s in p.sentences)
        lines.append(f"[the paragraph you edit] {text}" if p.paragraph_id == pid else text)
    return "\n\n".join(lines)


def editable(paper: Paper, frame: Frame) -> list[tuple[str, str, DraftParagraph]]:
    """The paragraphs an editor may say again, each with its section's id and heading: those
    with a sentence a model wrote (Data and Methods are the record's sentences, said in prose
    where they are written)."""
    return [
        (sec.section_id, sec.heading, p)
        for sec in paper.sections
        for p in sec.paragraphs
        if any(not frame.trusted(s) and s.origin == "model" for s in p.sentences)
    ]


def _edit(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    section_id: str,
    heading: str,
    paragraph: DraftParagraph,
    contract: ParagraphContract | None,
    rules: list[dict[str, Any]],
    refused_by,
) -> dict[str, Any]:
    """One paragraph: its edit when it carries what the paragraph carried and breaks nothing
    new, else nothing, with why."""
    pid = paragraph.paragraph_id
    fixed = {n for n, s in enumerate(paragraph.sentences, start=1) if s.origin == "code"}
    before = paragraph_problems(paragraph, contract, frame)

    def written(out: EditedParagraph) -> DraftParagraph:
        return as_code_wrote(edited_paragraph(paragraph, out), paragraph, contract, frame)

    def check(out: EditedParagraph, final: bool) -> list[str]:
        problems = form_problems(paragraph, fixed, out)
        if problems:
            return problems
        mend_edit(out, frame)
        edit = written(out)
        new = refused_by.counted(paragraph_problems(edit, contract, frame)) - refused_by.counted(
            before
        )
        if new:
            return list(new)
        why = refused_by.paper(paper, edit)
        return [why] if why else []

    out, left = ask(
        ctx,
        f"reader-edit-{pid}",
        role="stage",
        system=system_for(heading),
        task=editor_task(
            heading,
            paragraph,
            fixed,
            section_reading(paper, section_id, pid, frame),
            (contract.adds or contract.job) if contract else "",
            _marks(paragraph, frame),
            rules,
            glossary(frame.evidence.pkg)["terms"],
        ),
        schema=EditedParagraph,
        check=check,
    )
    was = [s.text for s in paragraph.sentences]
    if left:
        return {"paragraph_id": pid, "done": "kept", "why": left, "was": was}
    edit = written(out)
    if same(paragraph, edit):
        return {"paragraph_id": pid, "done": "unchanged", "was": was}
    return {
        "paragraph_id": pid,
        "done": "edited",
        "was": was,
        "now": [s.text for s in edit.sentences],
        "edit": edit,
    }


class Refusals:
    """Why an edit is not taken, as the paper's own checks say it."""

    def __init__(self, contracts: dict[str, ParagraphContract], frame: Frame, faults: Faults):
        from logos_writing.steps.whole import _counted, broken

        self.contracts, self.frame, self.faults = contracts, frame, faults
        self.counted, self._broken = _counted, broken

    def paper(self, paper: Paper, edit: DraftParagraph) -> str | None:
        return self._broken(
            paper,
            paper.replace_paragraph(edit),
            edit.paragraph_id,
            self.contracts,
            self.frame,
            self.faults,
        )


def edit_for_reader(
    ctx: RunContext, frame: Frame, paper: Paper, faults: Faults, only: set[str] | None = None
) -> tuple[Paper, list[dict[str, Any]]]:
    """The paper with each paragraph a model wrote edited for its reader where the edit holds,
    and what became of each. ``only``: the paragraphs to edit, when not all (those a revision
    wrote again)."""
    # One pass, past the stage's time too: an edit is asked for once and never sent back there,
    # so it costs one call a paragraph and what it breaks is simply not taken.
    if not ctx.settings.reader_edit:
        return paper, []
    contracts = contracts_of(ctx)
    refusals = Refusals(contracts, frame, faults)
    rules = reader_rules(ctx)
    chosen = [
        (sid, heading, p)
        for sid, heading, p in editable(paper, frame)
        if (only is None or p.paragraph_id in only)
        # A paragraph written free was edited for its reader as it was written, and judged.
        and not free_paragraph(p.paragraph_id)
    ]
    jobs = [
        lambda sid=sid, heading=heading, p=p: _edit(
            ctx, frame, paper, sid, heading, p, contracts.get(p.paragraph_id), rules, refusals
        )
        for sid, heading, p in chosen
    ]
    record: list[dict[str, Any]] = []
    for result in side_by_side(ctx, jobs):
        edit = result.pop("edit", None)
        if edit is not None:
            # Held again as the paper now stands: an edit placed before it may have changed
            # what the section or the paper holds.
            why = refusals.paper(paper, edit)
            if why is None:
                paper = paper.replace_paragraph(edit)
            else:
                result = {**result, "done": "kept", "why": [why]}
        record.append(result)
    return paper, record
