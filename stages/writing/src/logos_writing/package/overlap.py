"""Text overlap with the sources: a sentence a model wrote never copies a source's words.

Each model-written sentence is held against the text the run has of every source (its abstract,
and the quotes of its card when cards reach the run). Eight or more words in a row in common is
copying: the sentence is written again. A sentence whose three-word sequences mostly come from
one source reads as a paraphrase too close to it, and is raised for the writer. Names, source
titles and the paper's own terms do not count: a sentence may name them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from logos_writing.paper import Paper
from logos_writing.sources import Source
from logos_writing.tokens import CITE, TOKEN

#: Words in a row in common that make copying.
RUN = 8
#: The share of a sentence's three-word sequences from one source that makes a close paraphrase.
CLOSE = 0.35
WORD = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)*")


@dataclass(frozen=True)
class Overlap:
    sentence_id: str
    source: str
    run: int
    share: float
    words: str

    @property
    def copied(self) -> bool:
        return self.run >= RUN

    def line(self) -> str:
        if self.copied:
            return (
                f"{self.sentence_id}: copies {self.run} words in a row of {self.source} "
                f"(“{self.words}”); write it in the paper's own words"
            )
        return (
            f"{self.sentence_id}: {self.share:.0%} of its three-word sequences come from "
            f"{self.source}; say it in the paper's own words"
        )


def _words(text: str, allowed: set[str]) -> list[str]:
    """The words of a text that can make copying: marks, citations and allowed words out."""
    text = CITE.sub(" ", TOKEN.sub(" ", text)).lower()
    return [w for w in WORD.findall(text) if w not in allowed]


def _longest(a: list[str], b: list[str]) -> tuple[int, int]:
    """The longest run of words in common, and where it starts in ``a``."""
    best, at = 0, 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best, at = cur[j], i - cur[j]
        prev = cur
    return best, at


def _grams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def overlaps(
    paper: Paper, sources: list[Source], terms: list[str], quotes: dict[str, list[str]] = ()
) -> list[Overlap]:
    """Every model sentence too close to a source. ``terms``: the paper's own terms;
    ``quotes``: the card quotes of each source, by key."""
    allowed = set()
    for t in terms:
        allowed |= set(WORD.findall(t.lower()))
    texts: dict[str, list[str]] = {}
    for s in sources:
        own = set(WORD.findall(s.title.lower())) | {
            w for a in s.authors for w in WORD.findall(a.lower())
        }
        body = " ".join([s.abstract, *(dict(quotes or {}).get(s.key, []))])
        if body.strip():
            texts[s.key] = [w for w in _words(body, set()) if w not in own]
    out = []
    for sid, sentence in paper.sentences():
        if sentence.origin != "model":
            continue
        mine = _words(sentence.text, allowed)
        if len(mine) < 3:
            continue
        grams = _grams(mine)
        for key, theirs in texts.items():
            run, at = _longest(mine, theirs)
            share = len(grams & _grams(theirs)) / len(grams) if grams else 0.0
            if run >= RUN or share > CLOSE:
                out.append(Overlap(sid, key, run, round(share, 3), " ".join(mine[at : at + run])))
    return out


def copied(found: list[Overlap]) -> list[str]:
    """The hard faults: copying."""
    return [o.line() for o in found if o.copied]


def close(found: list[Overlap]) -> list[str]:
    """The close paraphrases: raised, not blocking."""
    return [o.line() for o in found if not o.copied]
