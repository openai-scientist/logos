"""The argued sections as their reader meets them.

A section writer writes a paragraph to its contract: each planned sentence in its place, each
statement carried, every rule of the plan kept. The paragraph is right, and it reads as written to
rule: sentences that each do a job and do not follow from one another, a subject the reader has
not met, the point in the middle. Here an editor reads the finished section as its reader will,
every value printed, and says each paragraph again for that reader. What it follows is the bank's
rules of the sentence, the word and the paragraph for any section (where a sentence puts what the
reader knows and what is new, how soon its verb comes, how one sentence takes up the one before),
not a list held in code.

Code keeps the edit only when the paragraph carries what it carried: the same marks, citations
and placeholders, the same numbers and names; every sentence still said, each new sentence with
the statements of the sentences it says; code's sentences word for word; and no rule of the
paragraph, of its section or of the paper broken that was not broken before. A paragraph whose
edit does not pass stays as written, so the paper never waits on this step and never says more,
less or other than it said.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from logos_writing.paper import DraftParagraph, Sentence
from logos_writing.record_prose import carried_problems
from logos_writing.verbalize import HELD

#: How the bank marks a rule of every section.
ANY = "any"


class Edited(BaseModel):
    text: str = Field(min_length=1, description="One sentence of the paper")
    says: list[int] = Field(
        min_length=1,
        description="The numbers of the sentences of `sentences` this one says: one, or several "
        "when it joins them",
    )


class EditedParagraph(BaseModel):
    sentences: list[Edited] = Field(
        min_length=1, description="The paragraph as edited, one sentence per item, in order"
    )


EDITOR = """You are the copy editor of a research paper. You edit one paragraph of its HEADING
section so that a reader of the field takes its point at first reading.

`section` is the section as it stands, as the reader will see it, with every value printed; the
paragraph you edit is marked. `sentences` are that paragraph: each with its number, its text as
stored (with its marks) and `fixed` when code wrote it from the study's record. `point` is what
the paragraph is for.

How to edit. `rules` are the rules of the sentence, the word and the paragraph that the paper's
writing guide takes from its sources: follow each "rule", and each "suggestion" where it helps
the reader. An `example` shows a weak sentence and a better one, never words to copy. Read the
paragraph as its reader does, then say it again:
- The paragraph makes one point. Its first sentence states the point or leads to it, and each
  sentence after follows from the one before.
- A sentence opens on what the reader already has and ends on what is new and matters. Its
  subject is short, and its verb comes soon after it.
- Join two sentences that share one idea, split one that holds two, and put the sentences in
  the order a reader needs. Cut the words that add nothing.
- Keep one name for one thing (`terms`): never a synonym for variety.
- Write as the authors ("we") where the authors acted, in the tense each sentence has.
A paragraph that already reads well is given back as it is.

What must not change (checked by code; an edit that breaks one is not used):
- What the paragraph says. Every sentence of `sentences` is still said: each of yours lists in
  `says` the numbers of the sentences it says, and every number is in some `says`. Add no fact,
  reason, result, limit or judgement. Make no claim stronger or weaker: keep each hedge
  ("suggest", "may", "possible") and each verdict as it is.
- A `fixed` sentence is given back word for word, as its own item.
- One sentence an item: never two sentences in one `text`.
- Each sentence keeps its own verb of claim: use no claim verb the paragraph did not use
  ("show", "demonstrate", "establish"). Where the paragraph set two facts side by side, they
  stay side by side: add no word that makes one the cause or the consequence of the other
  ("because", "since", "so", "thus", "therefore", "hence").
- A citation bracket is kept whole, with all its keys in their order: never split one, join two
  or drop a key from it.
- Every `{{…}}` mark, `[@…]` citation and `[[…]]` placeholder appears exactly as written, no
  more often than before, and no other appears. A mark prints its own value with its noun
  (`marks` shows what each prints): type no number and no noun for it yourself, and read your
  sentence with what the mark prints in its place.
- Every number, date, identifier and name is written as before, and none is added.

When `refused` is given, code refused your earlier edit for those reasons: mend them, and where a
sentence cannot be changed without one of them, give it back as it was.
"""


def system_for(heading: str) -> str:
    return EDITOR.replace("HEADING", heading)


def editor_task(
    heading: str,
    paragraph: DraftParagraph,
    fixed: set[int],
    section: str,
    point: str,
    marks: dict[str, str],
    rules: list[dict[str, Any]],
    terms: dict[str, Any],
) -> dict[str, Any]:
    return {
        "kind": "reader_edit",
        "section_heading": heading,
        "paragraph_id": paragraph.paragraph_id,
        "point": point,
        "section": section,
        "sentences": [
            {"n": n, "text": s.text, **({"fixed": True} if n in fixed else {})}
            for n, s in enumerate(paragraph.sentences, start=1)
        ],
        "marks": marks,
        "terms": terms,
        "rules": rules,
    }


def edited_paragraph(paragraph: DraftParagraph, out: EditedParagraph) -> DraftParagraph:
    """The paragraph as edited: a sentence given back as it was is that sentence still; any
    other carries the statements of the sentences it says, with the role and the step of the
    first of them, and is read again by the verifier."""
    was = {s.text: s for s in paragraph.sentences}
    sentences = []
    for e in out.sentences:
        text = " ".join(e.text.split())
        if text in was:
            sentences.append(was[text])
            continue
        said = [paragraph.sentences[n - 1] for n in sorted(set(e.says))]
        statements = list(dict.fromkeys(x for s in said for x in s.statements))
        sentences.append(
            Sentence(text=text, role=said[0].role, statements=statements, step=said[0].step)
        )
    return paragraph.model_copy(update={"sentences": sentences})


def form_problems(paragraph: DraftParagraph, fixed: set[int], out: EditedParagraph) -> list[str]:
    """What an edit breaks before any rule of the paper is asked: a sentence left unsaid, a
    sentence of code changed, a mark, a number or a name lost, added or printed more often."""
    count = len(paragraph.sentences)
    problems = [
        f"says names sentence {n}, and the paragraph has {count}"
        for e in out.sentences
        for n in e.says
        if not 1 <= n <= count
    ]
    if problems:
        return problems
    said = {n for e in out.sentences for n in e.says}
    problems += [
        f"sentence {n} is said by none of yours: say it, or join it to another and list it in says"
        for n in range(1, count + 1)
        if n not in said
    ]
    texts = [" ".join(e.text.split()) for e in out.sentences]
    for n in sorted(fixed):
        own = paragraph.sentences[n - 1].text
        if not any(
            t == own and sorted(e.says) == [n] for t, e in zip(texts, out.sentences, strict=True)
        ):
            problems.append(f"sentence {n} is fixed: give it back word for word, as its own item")
    was = [s.text for s in paragraph.sentences]
    problems += carried_problems(was, texts)
    before, after = Counter(HELD.findall(" ".join(was))), Counter(HELD.findall(" ".join(texts)))
    problems += [
        f"{mark} appears {after[mark]} times and appeared {before[mark]}: print it no more often"
        for mark in sorted(after)
        if before[mark] and after[mark] > before[mark]
    ]
    return problems


def same(paragraph: DraftParagraph, edit: DraftParagraph) -> bool:
    return [s.text for s in paragraph.sentences] == [s.text for s in edit.sentences]
