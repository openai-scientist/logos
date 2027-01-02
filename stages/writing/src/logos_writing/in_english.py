"""The record's words in English, when the study was written in another language.

The paper is in English, and the record may not be: a question, a hypothesis or an objective goes
into the text as the record words it, so a study asked in Vietnamese gave a paper half in each
language. Such words are put into English once, before anything reads them, and every step reads
them so. The record itself is not changed: its bytes, its checksum and the original words, kept
beside the English ones, stay as they were handed over, and the researcher sees both before the
writing starts."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from logos_writing.record_prose import fixed_words

#: Where the words are kept, in the step that reads them first.
IN_ENGLISH = "RecordInEnglish.json"

#: A letter plain English does not use. Code only picks what to ask about: whether a text is in
#: English, with a name in it that is not, is the model's to say.
FOREIGN = re.compile(r"[^\W\d_a-zA-Z]")
#: What is no prose of the study: a work's own title and words, where data come from, an address.
#: Identifiers (``*_id``, ``*_ids``) are left too: other parts of the record name them.
NOT_PROSE = {"provenance", "citation", "doi", "url", "quote", "quotes", "path"}

TRANSLATE = """\
You put the words of a study's record into English for the paper that reports it. For each of
"texts", by its "n", give "english": the same statement in the plain English of a research paper.
Keep its meaning and its strength exactly: what is expected stays expected, a limit stays a limit,
nothing is added, explained or left out. Keep every number, identifier, column name, metric name
and abbreviation as it is written. Use one English term for one thing across all the texts. A text
that is in English already (a person's name in it may not be) comes back unchanged."""


class EnglishText(BaseModel):
    n: int
    english: str = Field(min_length=1)


class EnglishTexts(BaseModel):
    texts: list[EnglishText]


def foreign(*documents: Any) -> list[str]:
    """The texts of ``documents`` that may not be in English, each once, in the order they stand."""
    out: dict[str, None] = {}

    def read(x: Any) -> None:
        if isinstance(x, dict):
            for key, value in x.items():
                if key not in NOT_PROSE and not key.endswith(("_id", "_ids")):
                    read(value)
        elif isinstance(x, list):
            for value in x:
                read(value)
        elif isinstance(x, str) and " " in x.strip() and FOREIGN.search(x):
            out[x] = None

    for document in documents:
        read(document)
    return list(out)


def problems_of(out: EnglishTexts, texts: list[str]) -> list[str]:
    """What code checks of the English: every text once, with its numbers and names."""
    said = [t.n for t in out.texts]
    problems = [f"give text {n} once" for n in range(1, len(texts) + 1) if said.count(n) != 1]
    for t in out.texts:
        if not 1 <= t.n <= len(texts):
            problems.append(f"{t.n} is none of the texts given")
        elif lost := sorted(fixed_words(texts[t.n - 1]) - fixed_words(t.english)):
            problems.append(f"text {t.n}: keep as written {', '.join(lost)}")
    return problems


def put_in_english(ask, ctx, texts: list[str]) -> list[dict[str, str]]:
    """Each text with its English, those that were English already left out. ``ask``: the stage's
    structured call. Nothing foreign, no call."""
    if not texts:
        return []
    out, _ = ask(
        ctx,
        "in-english",
        role="stage",
        system=TRANSLATE,
        task={
            "kind": "in_english",
            "texts": [{"n": n, "text": t} for n, t in enumerate(texts, start=1)],
        },
        schema=EnglishTexts,
        check=lambda answer, final: problems_of(answer, texts),
    )
    english = {t.n: t.english.strip() for t in out.texts}
    return [
        {"original": t, "english": english[n]}
        for n, t in enumerate(texts, start=1)
        if english.get(n) and english[n] != t
    ]


def as_english(document: Any, words: dict[str, str]) -> Any:
    """``document`` with each text of ``words`` (original to English) in English, its prose only."""
    if isinstance(document, dict):
        return {
            k: v if k in NOT_PROSE or k.endswith(("_id", "_ids")) else as_english(v, words)
            for k, v in document.items()
        }
    if isinstance(document, list):
        return [as_english(v, words) for v in document]
    return words.get(document, document) if isinstance(document, str) else document
