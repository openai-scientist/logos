"""A gap the sources the paper read already answer is a citation that says what its sources do
not say.

A gap says what is not known among the studies reviewed. In RUN-011B the gap said it was not known
whether first-semester units approved predict the outcome in the study's data set, while the
abstract of a source the stage had read, on that data set, named those units among the most
influential predictors. No step read the gap against the sources.

Before the claims are locked, each gap is read against the sentences of the sources the paper
read (their abstracts and their quoted sentences) that share its key terms. A second reader, who
did not write the gap, says whether one of them reports what the gap says is not known, and
quotes it. Code keeps only an answer whose quote is word for word in that source. Such a gap
breaks a rule that holds for every paper (a citation says what its source says), so the lock
sends it back to be worded again.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from logos_writing import style
from logos_writing.parallel import side_by_side

#: The sentences of a source a gap is read against, at most, by how many key terms they share.
SENTENCES_PER_GAP = 24
#: The key terms two sentences share before a source sentence is read against a gap.
SHARED_TERMS = 2

GAP_READ = """\
You read one research gap of a paper against sentences of the studies the paper reviewed. The gap
says what is not known. Say whether one of the sentences reports, for the same question, what the
gap says is not known: a study that already did it, or already found it. A study on another
question, another outcome or another population does not answer the gap. Quote the sentence, word
for word, and give its source key. If no sentence answers the gap, say so with no quote. Do not
use what you know of the studies from elsewhere."""


class GapRead(BaseModel):
    answered: bool
    source: str = ""
    #: The source's sentence, word for word; "" when ``answered`` is false.
    quote: str = ""
    why: str = Field(default="", max_length=400)


def _sentences(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text or "") if t.strip()]


def _stems(text: str) -> set[str]:
    return style.stems(text) - style.stems(" ".join(style.FUNCTION_WORDS))


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[‘’“”\"']", "", text or "")).strip()


def candidates(gap: str, sources: list[Any]) -> list[dict[str, str]]:
    """The source sentences a gap is read against: each sentence of a source's abstract or quotes
    that shares at least ``SHARED_TERMS`` key terms with the gap, most shared first."""
    own = _stems(gap)
    found: list[tuple[int, str, str]] = []
    for s in sources:
        key = getattr(s, "key", "") or ""
        texts = [*_sentences(getattr(s, "abstract", "") or ""), *(getattr(s, "quotes", None) or [])]
        for t in dict.fromkeys(texts):
            shared = len(own & _stems(t))
            if key and shared >= SHARED_TERMS:
                found.append((shared, key, t))
    found.sort(key=lambda x: -x[0])
    return [{"source": k, "sentence": t} for _, k, t in found[:SENTENCES_PER_GAP]]


def read_problems(out: GapRead, given: list[dict[str, str]]) -> list[str]:
    """What code checks of the second reader's answer: an answered gap quotes one of the given
    sentences of the named source, word for word."""
    if not out.answered:
        return []
    quote = _plain(out.quote).lower()
    if len(quote.split()) < 5 or not any(
        g["source"] == out.source and quote in _plain(g["sentence"]).lower() for g in given
    ):
        return [
            "an answered gap quotes, word for word (at least five words), one of the given "
            "sentences, with that sentence's source key; if none answers it, set answered to false"
        ]
    return []


def contradicted_gaps(ask, ctx, gaps: dict[str, str], sources: list[Any]) -> list[dict[str, str]]:
    """Each gap a source the paper read already answers: its statement id, the source key, the
    source's sentence and why. ``ask``: the stage's structured call."""
    held = {sid: candidates(text, sources) for sid, text in gaps.items()}
    asked = [sid for sid in gaps if held[sid]]

    def job(sid: str):
        given = held[sid]
        return lambda: ask(
            ctx,
            f"gap-read-{sid}",
            role=ctx.settings.verify_model_role,
            system=GAP_READ,
            task={"kind": "gap_read", "gap": gaps[sid], "sentences": given},
            schema=GapRead,
            check=lambda o, final: read_problems(o, given),
        )

    answers = side_by_side(ctx, [job(sid) for sid in asked])  # no gap reads another
    return [
        {"statement_id": sid, "source": read.source, "sentence": read.quote, "why": read.why}
        for sid, (read, left) in zip(asked, answers, strict=True)
        if read.answered and not left
    ]
