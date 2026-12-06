"""The summary for readers outside the field: the tutoring team, an adviser, a student.

One structured call writes it from the locked statements the paper carries; code holds it to the
form a lay reader needs (at most ``LAY_WORDS`` words, sentences of at most ``LAY_SENTENCE_WORDS``,
no abbreviation, no numeral, no citation and no mark, each sentence carrying a statement) and to
the claim strength each statement allows; the verifier then reads each sentence against the
statements it carries. A sentence the verifier does not keep is left out; a summary left with
fewer than ``LAY_MIN`` sentences is not written, and the authors are told.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from logos_writing import style
from logos_writing.paper import DraftParagraph, Frame, Paper, Sentence, WrittenSection
from logos_writing.tokens import CITE, TOKEN

LAY_SUMMARY = "LaySummary.md"
LAY_WORDS = 200
LAY_SENTENCE_WORDS = 20
LAY_MIN = 3
#: Statements a lay summary may carry: what was found, what it means, its limits.
LAY_TYPES = ("finding", "conclusion", "implication", "limitation")
#: A word in capitals or with a digit inside: an abbreviation a lay reader cannot expand.
ACRONYM = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z]*|[A-Za-z]+\d[\w-]*)\b")
DIGIT = re.compile(r"\d")


class LaySentence(BaseModel):
    text: str = Field(min_length=1)
    statements: list[str] = Field(min_length=1)


class LaySummary(BaseModel):
    sentences: list[LaySentence] = Field(min_length=1)


def lay_problems(summary: LaySummary, frame: Frame) -> list[str]:
    """The form code holds the summary to, and the hard rules of every sentence."""
    problems = []
    total = sum(style.words(s.text) for s in summary.sentences)
    if total > LAY_WORDS:
        problems.append(f"the summary runs {total} words: at most {LAY_WORDS}")
    allowed = {
        k for k, s in frame.statements.items() if s.type in LAY_TYPES and s.status != "blocked"
    }
    for n, s in enumerate(summary.sentences, start=1):
        where = f"lay.s{n}"
        if style.words(s.text) > LAY_SENTENCE_WORDS:
            problems.append(f"{where}: {style.words(s.text)} words: at most {LAY_SENTENCE_WORDS}")
        if CITE.search(s.text) or TOKEN.search(s.text):
            problems.append(f"{where}: no citation and no mark: say it in plain words")
        if DIGIT.search(s.text):
            problems.append(f"{where}: no number: say what the result means in words")
        found = [w for w in ACRONYM.findall(s.text) if w not in frame.class_labels]
        if found:
            problems.append(f"{where}: “{found[0]}” is an abbreviation or a code: write it out")
        wrong = [x for x in s.statements if x not in allowed]
        if wrong:
            problems.append(
                f"{where}: {wrong} are not among the statements given ({sorted(allowed)[:8]})"
            )
        problems += frame.sentence_problems(
            where, Sentence(text=s.text, role="summary", statements=list(s.statements))
        )
    return problems


def as_paper(summary: LaySummary, title: str) -> Paper:
    """The summary as a paper of one paragraph, for the verifier."""
    return Paper(
        title=title,
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="lay",
                heading="Summary",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="lay-1",
                        sentences=[
                            Sentence(text=s.text, role="summary", statements=list(s.statements))
                            for s in summary.sentences
                        ],
                    )
                ],
            )
        ],
    )


def markdown(kept: list[str], title: str) -> str:
    return "\n".join(
        [
            f"# {title}: a summary for readers outside the field",
            "",
            " ".join(kept),
            "",
            "Each sentence says what a statement the authors approved says, and was checked "
            "against it.",
            "",
        ]
    )
