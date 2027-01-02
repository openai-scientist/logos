"""Data and Methods as a paper says them.

Code writes what the package states in fixed sentences: every value a ledger mark, every name the
package's own. They are right, and they read as a form filled in: one fact a sentence, the same
phrase said again for each item. Here a model says a paragraph of them as an author does, and code
keeps its version only when it holds what the fixed sentences hold: the same marks, citations,
code and placeholders; the same numbers, dates, identifiers and names of code; every abbreviation
still defined; every quotation still the record's words. A second reader then says whether a
sentence states what no fact states, or a fact is left out. A paragraph that does not pass keeps
code's sentences, so the paper never waits on this step and never says less than the record.

The fixed sentences stay the record: every later check reads the paper against them.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from logos_writing.paper import DEFINED_ABBREV, DraftParagraph, Sentence
from logos_writing.verbalize import HELD, SUPPLEMENTARY

#: What parts one word from the next when fixed words are told apart: space and the long dashes
#: of a range ("2008/09–2018/19" is two years, however they are joined).
BETWEEN = re.compile(r"[\s–—]+")
#: What stands around a word and is no part of it.
AROUND = "()[]{}.,;:!?“”\"'‘’…*"
#: A possessive ending: "H1's interval" holds H1.
POSSESSIVE = re.compile(r"['’]s$")
#: Words between quotation marks: the record's own.
QUOTED = re.compile(r"“([^”]*)”")


def bare(text: str) -> str:
    """``text`` without what it holds as a name (marks, citations, code, placeholders)."""
    return HELD.sub(" ", text)


def fixed_words(text: str) -> set[str]:
    """What prose may not change: each word with a digit in it (a number, a date, an identifier,
    a checksum) and each word with two capitals (an acronym, a name of code), as written."""
    out = set()
    for word in BETWEEN.split(bare(text)):
        word = POSSESSIVE.sub("", word.strip(AROUND))
        if any(c.isdigit() for c in word) or sum(c.isupper() for c in word) >= 2:
            out.add(word)
    return out


def _flat(text: str) -> str:
    return " ".join(text.split())


def carried_problems(facts: list[str], sentences: list[str]) -> list[str]:
    """What the prose ``sentences`` do not carry of the fixed sentences ``facts``, or hold beyond
    them. Empty: every name and value of the facts is there as written, and nothing else is."""
    if not sentences or any(not s.strip() for s in sentences):
        return ["the paragraph needs at least one sentence, and none of them empty"]
    was, now = " ".join(facts), " ".join(sentences)
    out: list[str] = []
    held_was, held_now = set(HELD.findall(was)), set(HELD.findall(now))
    out += [f"{h} is missing: keep it exactly as written" for h in sorted(held_was - held_now)]
    out += [f"{h} is not in the facts: remove it" for h in sorted(held_now - held_was)]
    fixed_was, fixed_now = fixed_words(was), fixed_words(now)
    out += [
        f"“{w}” of the facts is missing or written otherwise: write it exactly so"
        for w in sorted(fixed_was - fixed_now)
    ]
    out += [
        f"“{w}” is not in the facts: write each number, identifier and name as the facts do, "
        "and add none"
        for w in sorted(fixed_now - fixed_was)
    ]
    record = _flat(bare(was))
    out += [
        f"the quotation “{q}” is not the record's words: quote word for word, or say it in your "
        "own words without quotation marks"
        for q in QUOTED.findall(bare(now))
        if _flat(q).rstrip(".") not in record
    ]
    defined = set(DEFINED_ABBREV.findall(bare(now)))
    out += [
        f"{abbr} is no longer defined: keep its long form before it in brackets"
        for abbr in dict.fromkeys(DEFINED_ABBREV.findall(bare(was)))
        if abbr not in defined
    ]
    out += [
        f"“Supplementary Table {k}” is missing: name the table as the facts do"
        for k in SUPPLEMENTARY
        if f"Supplementary Table {k}" in was and f"Supplementary Table {k}" not in now
    ]
    return out


class ProseParagraph(BaseModel):
    sentences: list[str] = Field(
        min_length=1, description="The paragraph, one sentence of the paper per item, in order"
    )


class Added(BaseModel):
    sentence: int = Field(description="The number of the sentence")
    what: str = Field(description="What it states that no fact states")


class LeftOut(BaseModel):
    fact: int = Field(description="The number of the fact")
    what: str = Field(description="What of it the paragraph does not state")


class ProseReading(BaseModel):
    added: list[Added] = Field(default_factory=list)
    left_out: list[LeftOut] = Field(default_factory=list)


WRITER = """You are the author of a research paper, writing one paragraph of its {heading} section.

`facts` are the sentences code wrote from the study's record for this paragraph. They are right
and complete, and they read like a form: one fact a sentence, the same phrase said again for each
item. Say them in `sentences` as an author does in a paper.

What makes it read as a paper:
- Open on the fact the rest of the paragraph depends on, then give the facts in the order a
  reader needs to repeat the work. `paragraph_does` names what the paragraph does in the venue's
  outline: it tells you what to put first and is never said. No sentence is about the paragraph,
  the section or the paper itself ("This paragraph defines…"): say the fact (Writing Science,
  16.5).
- Where several facts share a method, a setting, a date or a reason, say the shared part once
  for all of them.
- The facts speak as the record ("the record fixes", "the plan records", "as recorded", "states
  that", "the study tested one planned hypothesis", "To answer the question, the study used").
  An author does not: say who did what to what ("We compared the tips of ...", "Trips were
  assigned at random"), and leave the frame of the record out. That frame is no fact.
- A group, a column and a model are called what they are ("trips that showed the new buttons"),
  and the name the data give it stands once, in brackets, where the paragraph first needs it.
- Join two facts in one sentence only where one explains, limits or continues the other, and
  split a sentence that holds too many. Two facts that only stand side by side keep a sentence
  each: "and" between them joins nothing ("We analysed the outcome and the data also include
  the sites"). Do not open one sentence after another the same way.
- Where an identifier stands for something the facts describe, say what it is in words where it
  first appears, with the identifier in brackets after it.
- `rules`, when given, are the paper's writing guide for the sentence and the word in this
  section: follow each "rule", and each "suggestion" where it helps the reader. The person a
  sentence is said in follows them (an act of the authors may take "we" where the facts say "the
  study"); the tense stays that of the facts. Keep the spelling `spelling` names.

What must not change:
- Every `{{{{…}}}}` mark, `[@…]` citation, `code` span and `[[…]]` placeholder of the facts
  appears in your sentences exactly as written, and no other does. A mark prints its own value
  with its noun (`marks` shows what each prints): write no number and no noun for it yourself.
- Every number, date, identifier and name of code is written exactly as the facts write it, and
  none is added. A number the facts write as a word stays that word.
- Text between quotation marks is the record's own words: keep it word for word, or say it in
  your own words without quotation marks.
- Add nothing the facts do not state: no reason, no result, no judgement of quality, no claim
  about other work. Leave no fact out, and no clause of one: when, after what or on what
  condition a thing was done is part of the fact.
- `said_elsewhere` holds the facts of the section's other paragraphs: do not say them here.

When `reader_found` is given, a reader of your earlier version found those faults: mend them and
change nothing else.
"""

READER = """You check one paragraph of a research paper's {heading} section against the facts it
was written from.

`facts` are numbered sentences from the study's record. `sentences` are the paragraph, numbered.
`marks` shows what each `{{{{…}}}}` mark prints. Wording is free: a fact may be merged with
others, split, moved or said in other words, and that is no fault. The frame of the record ("the
record states that", "the study tested one planned hypothesis") is no fact: leaving it out is none.

In `added`, name each sentence that states something no fact states: a reason, a result, a
judgement, or a relation between things that the facts do not give (which model had which
setting, which analysis tested which hypothesis, what was done before what); and each sentence
that states no fact at all and only says what the paragraph, the section or the paper does. In
`left_out`, name
each fact of which the paragraph says nothing, or says only part: a clause that says when, after
what or on what condition a thing was done ("…, each time after the outcomes had been seen") is
part of its fact, and a sentence that says the fact without it leaves it out. Leave a list empty
when there is nothing to name.
"""


def writer_task(
    heading: str,
    paragraph: DraftParagraph,
    steps: list[dict[str, Any]],
    marks: dict[str, str],
    elsewhere: list[str],
    spelling: str,
    reader_found: list[str],
    rules: list[dict[str, Any]] = (),
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "kind": "record_prose",
        "section": heading,
        "paragraph_id": paragraph.paragraph_id,
        "paragraph_does": steps or paragraph.move or "",
        "facts": [s.text for s in paragraph.sentences],
        "marks": marks,
        "said_elsewhere": elsewhere,
        "spelling": spelling,
    }
    if rules:
        task["rules"] = [
            {k: r[k] for k in ("level", "use", "statement", "example") if k in r} for r in rules
        ]
    if reader_found:
        task["reader_found"] = reader_found
    return task


def reader_task(
    heading: str, paragraph: DraftParagraph, sentences: list[str], marks: dict[str, str]
) -> dict[str, Any]:
    return {
        "kind": "record_prose_read",
        "section": heading,
        "paragraph_id": paragraph.paragraph_id,
        "facts": [{"n": n, "text": s.text} for n, s in enumerate(paragraph.sentences, start=1)],
        "sentences": [{"n": n, "text": t} for n, t in enumerate(sentences, start=1)],
        "marks": marks,
    }


def reading_problems(reading: ProseReading, facts: int, sentences: int) -> list[str]:
    """A reading that names a sentence or a fact the paragraph does not have."""
    out = [
        f"sentence {a.sentence} is not one of the {sentences} sentences"
        for a in reading.added
        if not 1 <= a.sentence <= sentences
    ]
    out += [
        f"fact {x.fact} is not one of the {facts} facts"
        for x in reading.left_out
        if not 1 <= x.fact <= facts
    ]
    return out


def found_by(reading: ProseReading) -> list[str]:
    """What the reader found, as the writer is told it."""
    return [f"sentence {a.sentence} adds: {a.what}" for a in reading.added] + [
        f"fact {x.fact} is left out: {x.what}" for x in reading.left_out
    ]


def as_paragraph(paragraph: DraftParagraph, sentences: list[str]) -> DraftParagraph:
    """``paragraph`` in prose: the record's sentences still, which no later step may change."""
    return DraftParagraph(
        paragraph_id=paragraph.paragraph_id,
        sentences=[Sentence(text=_flat(t), role="method", origin="code") for t in sentences],
        move=paragraph.move,
    )
