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
#: The row of the comparison tables that is the study itself.
THIS_STUDY = "This study"


def stated(card: EvidenceCard | None, field: str, abstract: str) -> str:
    """What a card quotes for ``field`` of a study's setting (who it studied, what outcome it
    predicted or explained, how it split or validated: not atoms a sentence rests on, read only
    for the table that sets the prior studies beside this one), each quote kept only when the
    source's abstract holds it word for word; ``n/r`` when the card quotes nothing there."""
    held = " ".join(abstract.split())
    quotes = [
        q for q in ((card.quotes.get(field) if card else None) or []) if " ".join(q.split()) in held
    ]
    return " ".join(dict.fromkeys(quotes)) or NOT_REPORTED


#: The heading of an abstract that a record's text carries in front of its first sentence
#: ("Abstract We predict …"): the record's label, not the authors' words.
ABSTRACT_LABEL = re.compile(r"^\s*Abstract[:.]?\s+(?=[A-Z])")


def as_quoted(text: str) -> str:
    """What a card quotes from a source, marked as the source's own words; ``n/r`` stays bare."""
    if text == NOT_REPORTED:
        return text
    # A quotation inside the quotation takes single marks, as a quote within a quote does.
    inner = ABSTRACT_LABEL.sub("", text).strip().replace("“", "‘").replace("”", "’")
    return f"“{inner}”"


def summary_rows(findings: list, sources: list[Source], pkg) -> list[list[str]]:
    """The prior studies at a glance: for each result the literature review recorded, the study,
    who it studied, how it validated, what it measured and what it reported, in the review's
    words, and whether an interval was given; then this study's row from the record. A study
    with several results has one row, its results joined."""
    by_card = {s.card_id: s for s in sources if s.card_id}
    rows: dict[str, list[list[str]]] = {}
    for f in findings:
        s = by_card.get(f.card_id)
        if s is None:
            continue
        value = "" if f.value is None else f" ({f.value:g}{f.unit or ''})"
        interval = (
            f"{f.ci_low:g} to {f.ci_high:g}"
            if f.ci_low is not None and f.ci_high is not None
            else "none reported"
        )
        rows.setdefault(f"{short_authors(s)} ({s.year or 'n.d.'})", []).append(
            [
                f.population or NOT_REPORTED,
                f.design or NOT_REPORTED,
                f.measure,
                f.claim + value,
                interval,
            ]
        )
    out = []
    for who, found in rows.items():
        column = [list(dict.fromkeys(x[j] for x in found)) for j in range(5)]
        out.append([who, *["; ".join(x for x in col if x) for col in column]])
    spec = pkg.protocol.specification
    primary = next((m for m in spec.metrics if m.primary), None)
    main = next((c for c in pkg.results.comparisons if c.role == "primary"), None)
    if main is not None:
        split = pkg.design.randomization.method if pkg.design.randomization else NOT_REPORTED
        out.append(
            [
                THIS_STUDY,
                spec.population or NOT_REPORTED,
                split or NOT_REPORTED,
                primary.name if primary else NOT_REPORTED,
                f"{main.label}: {main.estimate:+.3f}",
                f"{main.ci_low:.3f} to {main.ci_high:.3f}"
                if main.ci_low is not None and main.ci_high is not None
                else "none reported",
            ]
        )
    return out


def compared_sources(
    atoms: list[CardAtom], sources: list[Source], reported: set[str] | None = None
) -> list[tuple[Source, list[CardAtom]]]:
    """The studies the comparison with prior studies names, each with what its card quotes: the
    table's rows, and the works the reference list must hold for a reader to find them."""
    out = []
    for s in sources:
        mine = [a for a in atoms if a.key == s.key and a.quoted]
        if not s.card_id or not mine or (reported and s.card_id not in reported):
            continue
        out.append((s, mine))
    return out


def comparison_rows(
    atoms: list[CardAtom],
    sources: list[Source],
    pkg,
    cards: list[EvidenceCard] | None = None,
    reported: set[str] | None = None,
) -> list[list[str]]:
    """The prior studies set beside this one: for each card's paper its data, people, outcome,
    metric, split and findings in the source's own words, ``n/r`` where the card quotes none;
    then this study's row from the record. ``reported``: the cards whose reported result the
    literature review recorded; when given, only their studies are set beside this one (a paper
    read for a method or a caution reports no result to compare). ``cards``: the cards
    themselves, for what each quotes of the study's setting."""
    spec = pkg.protocol.specification
    by_id = {c.card_id: c for c in cards or []}
    rows = []
    for s, mine in compared_sources(atoms, sources, reported):
        who = short_authors(s)
        card = by_id.get(s.card_id)

        def said(kind: str, mine=mine) -> str:
            return " ".join(dict.fromkeys(a.quote for a in mine if a.kind == kind)) or NOT_REPORTED

        rows.append(
            [
                f"{who} ({s.year or 'n.d.'})",
                *[
                    as_quoted(x)
                    for x in (
                        said("data"),
                        stated(card, "population", s.abstract),
                        stated(card, "outcome", s.abstract),
                        said("metrics"),
                        stated(card, "split", s.abstract),
                        said("finding"),
                    )
                ],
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
    # The outcome as the Data section says it, when the data alone fix it.
    from logos_writing.verbalize import _binary_outcome

    classes = _binary_outcome(pkg.provenance.data[0]) if pkg.provenance.data else None
    rows.append(
        [
            THIS_STUDY,
            data,
            spec.population or NOT_REPORTED,
            f"{classes[0]} against {classes[1]}" if classes else NOT_REPORTED,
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
