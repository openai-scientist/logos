"""One guard for every change to the text after the draft: the read-back's rewrites, the
verifier's, the revision passes of journal fit and the revision that answers the reviewers. A
change is kept only when the paper it leaves breaks no fatal check of the text that the paper
before it kept: the same checks the editor and the sign-off run. A step that improves one
thing never pays for it with another."""

from __future__ import annotations

import difflib
import re
from collections import Counter
from collections.abc import Callable, Iterable

from logos_writing.blueprint import Skeleton
from logos_writing.gates import content_problems, length_sides
from logos_writing.paper import (
    Frame,
    Paper,
    ParagraphContract,
    SectionDraft,
    WrittenSection,
    draft_problems,
    free_sections,
)
from logos_writing.structure import definition_problems, structure_problems
from logos_writing.tree import ManuscriptTree, contracts_in

#: The faults of a paper, counted by place.
Faults = Callable[[Paper], Counter]
#: A sentence's number within its paragraph ("results-2.s3" names "results-2").
SENTENCE_NO = re.compile(r"(?<=\d)\.s\d+\b")


def paired(before: list[str], after: list[str]) -> list[tuple[int | None, int | None]]:
    """The sentences of a paragraph before and after a change, by place: one that only moved up
    or down pairs with itself, one that changed with what stands where it stood, one added or
    taken out with nothing. Paired by number alone, a paragraph whose first sentence was split
    read as changed throughout, and the answer to the reviewers said "Changed" of sentences
    nobody had touched (merged run 2)."""
    out: list[tuple[int | None, int | None]] = []
    for tag, b0, b1, a0, a1 in difflib.SequenceMatcher(
        None, before, after, autojunk=False
    ).get_opcodes():
        old, new = list(range(b0, b1)), list(range(a0, a1))
        if tag == "equal" or len(old) == len(new):
            out += zip(old, new, strict=True)
            continue
        # As many as the shorter side, each with the sentence most like it, in order.
        while old or new:
            if not old or not new:
                out += [(b, None) for b in old] + [(None, a) for a in new]
                break
            spare = abs(len(old) - len(new))
            if len(new) > len(old):
                k = max(range(spare + 1), key=lambda k: _like(before[old[0]], after[new[k]]))
                out += [(None, a) for a in new[:k]] + [(old[0], new[k])]
                old, new = old[1:], new[k + 1 :]
            else:
                k = max(range(spare + 1), key=lambda k: _like(before[old[k]], after[new[0]]))
                out += [(b, None) for b in old[:k]] + [(old[k], new[0])]
                old, new = old[k + 1 :], new[1:]
    return out


def _like(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def paper_faults(
    frame: Frame,
    *,
    tree: ManuscriptTree | None,
    define: list[str],
    skeletons: Iterable[Skeleton],
    exhibits: Iterable[str],
    core: dict[str, WrittenSection],
) -> Faults:
    """What the fatal checks of the text find in a paper, counted by paragraph, so that dropping
    or splitting a sentence does not renumber a fault into a new one. ``define``: the terms to
    define at first use; ``exhibits``: the figures and tables the paper must name; ``core``: the
    sections code writes."""
    skeletons, exhibits = list(skeletons), list(exhibits)
    # A sentence's own checks depend only on the sentence: one paper is checked many times over.
    cache: dict = {}
    # Each planned section's paragraph contracts: a change made after a section was approved is
    # held to the rules that section was approved under, as well as to the paper's.
    planned: dict[str, list[ParagraphContract]] = {}
    for c in contracts_in(tree) if tree is not None else []:
        planned.setdefault(c["section_id"], []).append(ParagraphContract.model_validate(c))

    def in_section(sec: WrittenSection) -> list[str]:
        """What a section's own rules find in it: an edit changes one section, and the others are
        not read again."""
        key = ("section", sec.model_dump_json())
        if key not in cache:
            cache[key] = draft_problems(
                SectionDraft(paragraphs=sec.paragraphs), planned[sec.section_id], frame
            )
        return cache[key]

    def found(paper: Paper) -> Counter:
        structure = structure_problems(paper, frame, tree) + definition_problems(
            paper, frame, define
        )
        # A section written free is held to the rules of its text, not to the plan's paragraphs.
        free = free_sections(paper)
        sections = [
            p
            for sec in paper.sections
            if sec.section_id in planned and sec.paragraphs and sec.section_id not in free
            for p in in_section(sec)
        ]
        checks = content_problems(
            paper,
            frame,
            exhibits=exhibits,
            core=core,
            skeletons=skeletons,
            structure=structure,
            cache=cache,
        )
        # The paper's length by side of the range, not by count: a section or a change is held
        # to moving the paper out of it, and the count is said once, at the gate on the whole.
        checks["length"] = length_sides(paper, frame)
        return Counter(
            SENTENCE_NO.sub("", p) for problems in [*checks.values(), sections] for p in problems
        )

    return found


def broken_form(before: Counter, edited: Paper, faults: Faults) -> str | None:
    """Why a change is undone: the paper it leaves has a fault the paper before it did not.
    ``before``: the faults of the paper without the change."""
    new = faults(edited) - before
    return f"the change broke what the paper kept: {next(iter(new))}" if new else None


def with_text(paper: Paper, sentence_id: str, text: str) -> Paper:
    """The paper with one body sentence worded anew, nothing else changed."""
    pid, _, n = sentence_id.rpartition(".s")
    para = paper.paragraph(pid)
    if para is None or not n.isdigit() or not 0 < int(n) <= len(para.sentences):
        return paper
    sentences = list(para.sentences)
    sentences[int(n) - 1] = sentences[int(n) - 1].model_copy(update={"text": text})
    return paper.replace_paragraph(para.model_copy(update={"sentences": sentences}))
