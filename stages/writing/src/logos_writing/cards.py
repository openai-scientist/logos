"""The literature cards of the hypothesis stage, as atoms a sentence may rest on.

A card says, in the hypothesis stage's words, what a prior study used, measured and found. Those
words are a summary, not the source: a paper may say only what the source itself states. So each
sentence of a card's findings and limitations becomes an atom, and its quote is the sentence of the
verified source's abstract that says most of what it says, copied as it stands. An atom with no
such sentence has no quote: nothing the paper says may rest on it, and the authors are told.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from logos_contract.artifacts import EvidenceCard

from logos_writing import style
from logos_writing.sources import Source, short_authors

#: The share of an atom's own words its quote must hold for the quote to say what it says.
QUOTE_OVERLAP = 0.5
#: A value a card's finding states: its quote must state it too.
NUMBER = re.compile(r"\d+(?:\.\d+)?")
#: The fields of a card that become atoms, by the kind of atom they make.
KINDS: dict[str, Literal["finding", "limitation", "data", "metrics", "theory"]] = {
    "findings": "finding",
    "limitations": "limitation",
    "data": "data",
    "metrics": "metrics",
    # the theory or mechanism the source says it rests on
    "theory": "theory",
}


@dataclass
class CardAtom:
    atom_id: str  # "CARD:<card id>.finding1"
    card_id: str
    key: str  # the citation key of the card's source
    kind: Literal["finding", "limitation", "data", "metrics", "theory"]
    text: str  # the card's sentence
    quote: str  # the source's own sentence that says it; "" when the source says none

    @property
    def quoted(self) -> bool:
        return bool(self.quote)

    def as_json(self) -> dict:
        return {
            "atom_id": self.atom_id,
            "card_id": self.card_id,
            "key": self.key,
            "kind": self.kind,
            "text": self.text,
            "quote": self.quote,
        }


def _words(text: str) -> set[str]:
    return style.stems(text) - style.stems(" ".join(style.FUNCTION_WORDS))


def _values(text: str) -> set[str]:
    return set(NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)))


def quote_for(text: str, abstract: str, result: bool = False) -> str:
    """The sentence of the abstract that holds most of the words of ``text``, as it stands; ""
    when no sentence holds enough of them to say it. A result (``result``) is said only by a
    sentence that gives its values, however many of its words another shares."""
    own = _words(text)
    if not own or not abstract.strip():
        return ""
    values = _values(text) if result else set()
    best, share = "", 0.0
    for sentence in style.split_sentences(abstract):
        if not values <= _values(sentence):
            continue
        held = len(own & _words(sentence)) / len(own)
        if held > share:
            best, share = sentence.strip(), held
    return best if share >= QUOTE_OVERLAP else ""


def source_of(card: EvidenceCard, sources: list[Source]) -> Source | None:
    """The verified source a card is about: the one resolved for it, else the one with its DOI."""
    verified = [s for s in sources if s.status == "verified"]
    mine = next((s for s in verified if s.card_id == card.card_id), None)
    if mine is not None:
        return mine
    doi = (card.doi or "").lower()
    return next((s for s in verified if doi and s.doi.lower() == doi), None)


def claims_of(text: str) -> list[str]:
    """The claims of a card's text: its sentences, and within a sentence each clause a semicolon
    joins outside brackets, for a card often joins two results in one sentence the source says
    in two ("A achieves 0.70; adding B improves it to 0.79"), and a quote holds only one."""
    out: list[str] = []
    for sentence in style.split_sentences(text):
        depth, start = 0, 0
        for i, ch in enumerate(sentence):
            depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(ch, 0)
            if ch == ";" and depth == 0:
                out.append(sentence[start:i])
                start = i + 1
        out.append(sentence[start:])
    return [c.strip() for c in out if c.strip()]


def card_atoms(cards: list[EvidenceCard], sources: list[Source]) -> list[CardAtom]:
    """Every claim of every card whose source is verified, with the source's own sentence that
    says it."""
    out: list[CardAtom] = []
    for card in cards:
        source = source_of(card, sources)
        if source is None or not source.key:
            continue
        for field, kind in KINDS.items():
            told = getattr(card, field) or ""
            for n, sentence in enumerate(claims_of(told), start=1):
                out.append(
                    CardAtom(
                        atom_id=f"CARD:{card.card_id}.{kind}{n}",
                        card_id=card.card_id,
                        key=source.key,
                        kind=kind,
                        text=sentence.strip(),
                        quote=quote_for(sentence, source.abstract, result=kind == "finding"),
                    )
                )
    return out


#: A cell the card does not report: never guessed.
NOT_REPORTED = "n/r"


def comparison_rows(atoms: list[CardAtom], sources: list[Source], pkg) -> list[list[str]]:
    """The prior studies set beside this one: for each card's paper its data, metric and
    findings in the source's own words, ``n/r`` where the card reports none; then this study's
    row from the record. Population, outcome and split are not on a card: ``n/r`` for each."""
    spec = pkg.protocol.specification
    rows = []
    for s in sources:
        mine = [a for a in atoms if a.key == s.key and a.quoted]
        if not s.card_id or not mine:
            continue
        who = short_authors(s)

        def said(kind: str, mine=mine) -> str:
            return " ".join(dict.fromkeys(a.quote for a in mine if a.kind == kind)) or NOT_REPORTED

        rows.append(
            [
                f"{who} ({s.year or 'n.d.'})",
                said("data"),
                NOT_REPORTED,
                NOT_REPORTED,
                said("metrics"),
                NOT_REPORTED,
                said("finding"),
            ]
        )
    primary = next((m for m in spec.metrics if m.primary), None)
    main = next((c for c in pkg.results.comparisons if c.role == "primary"), None)
    result = NOT_REPORTED
    if main is not None and main.estimate is not None:
        result = f"{main.label}: {main.estimate:+.3f}" + (
            f" (95% interval {main.ci_low:.3f} to {main.ci_high:.3f})"
            if main.ci_low is not None and main.ci_high is not None
            else ""
        )
    data = pkg.provenance.data[0].name if pkg.provenance.data else NOT_REPORTED
    split = pkg.design.randomization.method if pkg.design.randomization else NOT_REPORTED
    rows.append(
        [
            "This study",
            data,
            spec.population or NOT_REPORTED,
            NOT_REPORTED,
            primary.name if primary else NOT_REPORTED,
            split or NOT_REPORTED,
            result,
        ]
    )
    return rows


def theories(atoms: list[CardAtom], cards: list[EvidenceCard]) -> list[dict]:
    """The theories the sources state, each with the hypotheses it was drawn on before any result
    (the hypotheses the hypothesis stage handed the card for): explaining another hypothesis's
    finding by it is a reading after the results, which the paper says it is."""
    before = {c.card_id: list(c.hypothesis_ids) for c in cards}
    return [
        {
            "atom_id": a.atom_id,
            "key": a.key,
            "theory": a.quote,
            "drawn_on_before": before.get(a.card_id, []),
        }
        for a in atoms
        if a.kind == "theory" and a.quoted
    ]
