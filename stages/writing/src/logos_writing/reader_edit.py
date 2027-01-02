"""The argued sections as their reader meets them.

A section writer writes a paragraph to its contract: each planned sentence in its place, each
statement carried, every rule of the plan kept. The paragraph is right, and it reads as written to
rule: sentences that each do a job and do not follow from one another, a subject the reader has
not met, the point in the middle. Here an editor reads the finished section as its reader will,
every value printed, and says each paragraph again for that reader. What it follows is the bank's
rules of the sentence, the word and the paragraph for any section (where a sentence puts what the
reader knows and what is new, how soon its verb comes, how one sentence takes up the one before),
not a list held in code. The same edit removes the habits of machine prose (the humanizer
pass the Writing Workspace asks of its papers), within the same limits: it changes how a
paragraph reads, never what it says.

Code keeps the edit only when the paragraph carries what it carried: the same marks, citations
and placeholders, the same numbers and names; every sentence still said, each new sentence with
the statements of the sentences it says; code's sentences word for word; and no rule of the
paragraph, of its section or of the paper broken that was not broken before. A paragraph whose
edit does not pass stays as written, so the paper never waits on this step and never says more,
less or other than it said.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from logos_writing.craft import content_words
from logos_writing.paper import DraftParagraph, Sentence
from logos_writing.record_prose import carried_problems
from logos_writing.tokens import cite_keys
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


class EditedOnFinding(Edited):
    rests_on: list[str] = Field(
        default_factory=list,
        description="For a sentence that says what a finding asks to add: the ids in `statements` "
        "of what it says. Empty for any other sentence",
    )


class ParagraphOnFindings(EditedParagraph):
    """An edit that carries out the researcher's findings: a sentence it adds names the paper's
    statements it says, which the verifier then reads it against. An added sentence carried only
    the statements of the sentence beside it, and I16's Conclusion lost the one that says what a
    claim of the Discussion says: the verifier was never shown that claim."""

    sentences: list[EditedOnFinding] = Field(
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
- Let it read as a careful researcher wrote it, not a machine (the humanizer pass). Remove, where
  they appear: "not X but Y" contrasts and one-line closers that say the point again; openers
  that announce instead of state ("It is worth noting that", "Importantly,"); lists of three
  made for their rhythm, and the same first word for sentence after sentence; a dash joining
  clause after clause; two hedges on one claim ("may potentially suggest": keep the one the
  claim needs); inflated words (crucial, pivotal, delve, underscore, highlight as a verb,
  showcase, landscape, intricate, valuable, enhance, notably, additionally, robust where it is
  not the statistical term); significance claimed for an ordinary fact; talk about the paper
  itself ("this section"). Vary the length of the sentences.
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
- A sentence with a citation bracket is not split in two: the bracket stands for all it says, and
  the part left without it would tell others' work with no source.
- Every `{{…}}` mark, `[@…]` citation and `[[…]]` placeholder appears exactly as written, no
  more often than before, and no other appears. A mark prints its own value with its noun
  (`marks` shows what each prints): type no number and no noun for it yourself, and read your
  sentence with what the mark prints in its place.
- Every number, date, identifier and name is written as before, and none is added.

When `refused` is given, code refused your earlier edit for those reasons: mend them, and where a
sentence cannot be changed without one of them, give it back as it was.
"""


#: What the editor is told when the researcher asked for a change in the paragraph. Their finding
#: was given as one more rule of style under "add no fact", and the I16 paper's Discussion and
#: Conclusion came back word for word: the edit obeyed the limit, never the finding.
FINDINGS = """`findings` is what the researcher, whose paper this is, asks of this paragraph after
reading it: what they `found` and what they `ask`. Carry out every finding first, before any rule
of style:
- Add, replace, move or take out what it asks for, and only that. What a finding gives (a
  sentence, a fact, a mark, a name) is the one thing you may add: for it, and for nothing else,
  the limits below on adding and on strength give way.
- Where a finding gives a sentence in quotation marks, write that sentence in its words, with
  each mark where it stands. Change it only as far as it must follow from the sentence before.
- A sentence of yours that replaces others lists them in `says`. One that is only added lists the
  sentence it goes with.
- What you add says no more than `record` holds (the study's Data and Methods) and `statements`
  say (what the paper states, by id): name in `rests_on` the ids of the statements a sentence of
  yours says. The paper's verifier reads it against those, and a sentence it refuses loses the
  whole edit. Where a finding's words go beyond them, say that part as they say it.
- A study a finding asks for is in `sources`, by its mark: cite it by that mark, in the sentence
  that says what it found, and say no more of it than its own words there.
- What no finding speaks of stays as it is.
A paragraph with a finding is never given back unchanged.

"""
LIMITS = "What must not change (checked by code"


def system_for(heading: str, findings: bool = False) -> str:
    text = EDITOR.replace(LIMITS, FINDINGS + LIMITS) if findings else EDITOR
    return text.replace("HEADING", heading)


def editor_task(
    heading: str,
    paragraph: DraftParagraph,
    fixed: set[int],
    section: str,
    point: str,
    marks: dict[str, str],
    rules: list[dict[str, Any]],
    terms: dict[str, Any],
    findings: Sequence[dict[str, str]] = (),
    held: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "reader_edit",
        "section_heading": heading,
        "paragraph_id": paragraph.paragraph_id,
        "point": point,
        **({"findings": list(findings), **(held or {})} if findings else {}),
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
        named = e.rests_on if isinstance(e, EditedOnFinding) else []
        statements = list(dict.fromkeys([*(x for s in said for x in s.statements), *named]))
        sentences.append(
            Sentence(text=text, role=said[0].role, statements=statements, step=said[0].step)
        )
    return paragraph.model_copy(update={"sentences": sentences})


def said_by_one(
    before: DraftParagraph, after: DraftParagraph, claims: dict[str, str]
) -> DraftParagraph:
    """A claim one sentence of the paragraph stated is still stated by one once it is edited: the
    one that says most of its words. ``claims``: the locked claims, each in its own words. An
    edit that parts a sentence, or says two in three, gave the claim to every sentence that
    named the old one, and the paper then "says the main point again" (COIL run 1356f196: the
    finding on the Discussion's opening lost for it, on every try)."""
    sentences = list(after.sentences)
    for x, words in claims.items():
        holds = [k for k, s in enumerate(sentences) if x in s.statements]
        if len(holds) < 2 or sum(x in s.statements for s in before.sentences) != 1:
            continue
        own = content_words(_plain(words))
        keeps = max(holds, key=lambda k: (len(own & content_words(_plain(sentences[k].text))), -k))
        for k in holds:
            if k != keeps:
                s = sentences[k]
                sentences[k] = s.model_copy(
                    update={"statements": [y for y in s.statements if y != x]}
                )
    return after.model_copy(update={"sentences": sentences})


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
    problems += parted_problems(paragraph, out)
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


def parted_problems(paragraph: DraftParagraph, out: EditedParagraph) -> list[str]:
    """A cited sentence split so that a part of it stands without its sources (COIL's
    Introduction: "simulation studies found …; … [@a; @b]" became two sentences, and the one on
    the simulation studies cited none). A sentence added for a finding names the one it goes with
    and what it rests on, and is no part of it."""
    problems = []
    for n, was in enumerate(paragraph.sentences, start=1):
        cited = set(cite_keys(was.text))
        parts = [
            e for e in out.sentences if n in e.says and not (getattr(e, "rests_on", None) or [])
        ]
        if not cited or len(parts) < 2:
            continue
        problems += [
            f"sentence {n} is split and “{_opening(e.text)} …” is left without its citation: keep "
            f"sentence {n} as one sentence"
            for e in parts
            if not cited & set(cite_keys(e.text))
        ]
    return problems


def _opening(text: str) -> str:
    return " ".join(text.split()[:6])


def same(paragraph: DraftParagraph, edit: DraftParagraph) -> bool:
    return [s.text for s in paragraph.sentences] == [s.text for s in edit.sentences]


#: Words a finding gives between quotation marks, and how many make a wording to look for: fewer
#: name a term, which a finding may as well ask to be dropped.
GIVEN = re.compile(r"“([^“”]+)”")
GIVEN_WORDS = 4
#: The share of a given wording's content words the paragraph holds once it is written there: the
#: rest is what joins it to its neighbours.
GIVEN_SHARE = 0.75


def _plain(text: str) -> str:
    return " ".join(HELD.sub(" ", text).split())


def not_carried_out(suggestion: str, before: str, after: str) -> list[str]:
    """What a finding gives in so many words that the text does not say once revised: each wording
    its suggestion quotes that the text did not hold, looked for by its marks and its content
    words. A quotation cut short (“… and cannot rule out …”) names a sentence and gives none.
    Empty when the finding gives no wording: what it asks is then for its reader."""
    out = []
    held, said = set(HELD.findall(after)), content_words(_plain(after))
    for given in GIVEN.findall(suggestion):
        words = content_words(_plain(given))
        named = " ".join(given.split()) in " ".join(before.split())
        if named or "…" in given or len(given.split()) < GIVEN_WORDS:
            continue
        lost = [m for m in dict.fromkeys(HELD.findall(given)) if m not in held]
        if lost or len(words & said) < GIVEN_SHARE * len(words):
            out.append(
                f"the finding gives “{given}” and the paragraph does not say it"
                + (f" ({', '.join(lost)} not printed)" if lost else "")
            )
    return out
