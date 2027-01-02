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
from logos_writing.studies import data_named, several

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


def _titled(title: str) -> str:
    """A title as its words alone, so that case and punctuation do not tell two copies apart."""
    return " ".join(re.findall(r"\w+", title.lower()))


def source_of(card: EvidenceCard, sources: list[Source]) -> Source | None:
    """The verified source a card is about: the one resolved for it, else the one with its DOI,
    else, for a card that gives no DOI, the one with its title. A paper kept twice came once
    without its DOI, and what that card said the paper found reached no one (joint paper of
    Abalone, Pen Digits and Letter Recognition: the study nearest to the question was cited for
    its design alone)."""
    verified = [s for s in sources if s.status == "verified"]
    mine = next((s for s in verified if s.card_id == card.card_id), None)
    if mine is not None:
        return mine
    if doi := (card.doi or "").lower():
        return next((s for s in verified if s.doi.lower() == doi), None)
    title = _titled(card.title or "")
    return next((s for s in verified if title and _titled(s.title) == title), None)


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
        if not any(a.quoted and a.card_id == card.card_id for a in out):
            out += abstract_findings(card, source)
    return out


#: The words a sentence of the abstract must share with the card, when it gives no value, to
#: stand for what the card says the study found.
ABSTRACT_SHARED = 1
#: How many of the card's subject words the first such sentence leaves out a second must hold,
#: for the card to tell of a second result ("poor calibration, but not better discrimination").
ABSTRACT_SECOND = 3
#: The shortest word stem that names a subject, for that match.
SUBJECT_WORD = 5


def abstract_findings(card: EvidenceCard, source: Source) -> list[CardAtom]:
    """The results a kept study's abstract states, as the card's findings, when no sentence of
    the card is in the abstract (a card the literature review wrote from the full text, which the
    paper cannot quote), in the source's own words, so the paper cites only what a reader finds
    in the abstract: each sentence that gives values, and the sentence that shares most of the
    card's subject words, values or not, with a second where the card tells of two results
    (I16: King and Zeng's card on prior correction rested only on "save as much as 99% of their
    data collection costs", cited for data-collection cost, while "We recommend corrections that
    outperform existing methods" stood beside it)."""
    own = _words(" ".join(getattr(card, f) or "" for f in KINDS))
    sentences = [s.strip() for s in style.split_sentences(source.abstract) if s.strip()]

    def shared(sentence: str, wanted: set[str] = own) -> set[str]:
        # words of a subject, not short ones a stop list misses ("than", "has")
        return {w for w in wanted & _words(sentence) if len(w) >= SUBJECT_WORD}

    best = max(sentences, key=lambda s: len(shared(s)), default="") if own else ""
    best = best if len(shared(best)) >= ABSTRACT_SHARED else ""
    left = own - shared(best)
    # An abstract tells its results after its aim and methods: a second stands after the first.
    after = sentences[sentences.index(best) + 1 :] if best else []
    second = max(after, key=lambda s: len(shared(s, left)), default="")
    second = second if len(shared(second, left)) >= ABSTRACT_SECOND else ""
    # The year the source came out is no value it found ("Copyright © 2017 John Wiley & Sons").
    out = {str(source.year)} if source.year else set()
    picked = [s for s in sentences if _values(s) - out or s in (best, second)]
    return [
        CardAtom(
            atom_id=f"CARD:{card.card_id}.abstract{n}",
            card_id=card.card_id,
            key=source.key,
            kind="finding",
            text=sentence,
            quote=sentence,
        )
        for n, sentence in enumerate(picked, start=1)
    ]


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


#: One end of an interval, with either minus sign.
_BOUND = r"[-−–+]?\d+(?:\.\d+)?%?"
#: An interval written out in a sentence: "95% CI −0.002 to 0.004", "95% interval [0.1, 0.3]".
INTERVAL_IN_WORDS = re.compile(
    r"\d+(?:\.\d+)?\s*%\s*(?:CIs?|(?:confidence |credible )?intervals?)\b(?:\s*\(CIs?\))?"
    rf"[\s:,=(\[]*({_BOUND})\s*(?:to|,|–|-)\s*({_BOUND})"
)


def interval_in(text: str) -> str:
    """The first interval a text writes out, as "low to high"; empty when it writes none."""
    m = INTERVAL_IN_WORDS.search(text or "")
    return f"{m[1]} to {m[2]}" if m else ""


def _interval(finding, source: Source) -> str:
    """The interval of one reported result: the review's own fields, else the one its words
    write out. "none reported" is said of a source only when its abstract writes none either;
    where the abstract holds one for another result, the review recorded none for this one
    (I16: Ahn et al.'s row read "none reported" beside "95% CI −0.002 to 0.004")."""
    if finding.ci_low is not None and finding.ci_high is not None:
        return f"{finding.ci_low:g} to {finding.ci_high:g}"
    said = interval_in(finding.claim) or interval_in(getattr(finding, "quote", "") or "")
    return said or (NOT_REPORTED if interval_in(source.abstract) else "none reported")


#: A word a line's end broke in a text taken from a page ("overesti- mated").
BROKEN_WORD = re.compile(r"(?<=[a-z])- (?=([a-z]+))")


def unbroken(text: str) -> str:
    """A text taken from a page with its broken words whole again. A hyphen before a function
    word is the author's own ("pre- and post-treatment") and stays."""
    return BROKEN_WORD.sub(lambda m: m[0] if m[1] in style.FUNCTION_WORDS else "", text)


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
        if not is_prose(f.claim):
            # a run of numbers lifted from a table of the full text is no result in the review's
            # words (I16: Machado et al.'s row read "RF -0.01 0.01 0.02 -0.04adult XGB …")
            continue
        rows.setdefault(f"{short_authors(s)} ({s.year or 'n.d.'})", []).append(
            [
                f.population or NOT_REPORTED,
                f.design or NOT_REPORTED,
                f.measure,
                unbroken(f.claim) + value,
                _interval(f, s),
            ]
        )
    out = []
    for who, found in rows.items():
        column = [_once([x[j] for x in found]) for j in range(5)]
        out.append([who, *["; ".join(x for x in col if x) for col in column]])
    spec = pkg.protocol.specification
    primary = next((m for m in spec.metrics if m.primary), None)
    mains = main_results(pkg)
    if mains:
        split = pkg.design.randomization.method if pkg.design.randomization else NOT_REPORTED
        out.append(
            [
                THIS_STUDY,
                spec.population or NOT_REPORTED,
                split or NOT_REPORTED,
                _measures(pkg, primary),
                "; ".join(f"{c.label}: {_signed(c.estimate, c, pkg)}" for c in mains),
                "; ".join(
                    f"{_plain(c.ci_low, c, pkg)} to {_plain(c.ci_high, c, pkg)}"
                    if c.ci_low is not None and c.ci_high is not None
                    else "none reported"
                    for c in mains
                ),
            ]
        )
    return out


def _once(said: list[str]) -> list[str]:
    """What several cards of one study say, each thing once: a sentence another card quotes with
    more of its passage is said there. All but the last lose their stop, which the "; " that
    joins them stands for ("… overestimated.; The use of … overestimated.")."""
    held = [x for x in dict.fromkeys(s.strip() for s in said) if x]
    bare = [x.rstrip(".") for x in held]
    kept = [x for i, x in enumerate(held)
            if not any(bare[i] in b for j, b in enumerate(bare) if j != i and
                       (len(b) > len(bare[i]) or j < i))]  # fmt: skip
    return [*(x.rstrip(".") for x in kept[:-1]), *kept[-1:]]


def _places(c, pkg) -> int:
    """The decimals of one comparison's row: its estimate and interval share them, enough that
    none that is not zero prints as zero (I16: "+0.000", "−0.000 to 0.000")."""
    from logos_writing.evidence import margins_of, shared_places

    return shared_places([c], margins_of(pkg))[c.comparison_id]


def _plain(value: float, c, pkg) -> str:
    return f"{value:.{_places(c, pkg)}f}".replace("-", "−")


def _signed(value: float, c, pkg) -> str:
    return f"{value:+.{_places(c, pkg)}f}".replace("-", "−")


def _measures(pkg, primary) -> str:
    """The metrics this study's results are in, in their order (I16: "Brier score" beside an
    ROC AUC difference), else the primary metric."""
    names = {m.metric_id: m.name for m in pkg.protocol.specification.metrics}
    used = list(dict.fromkeys(names.get(c.metric_id, "") for c in main_results(pkg)))
    return "; ".join(n for n in used if n) or (primary.name if primary else NOT_REPORTED)


def is_prose(text: str) -> bool:
    """Whether a result is said in words, not a run of numbers and labels lifted from a table:
    fewer numbers than words of three letters or more ("Enrolment variables alone" is one)."""
    words = len(re.findall(r"[A-Za-z]{3,}", text or ""))
    return words > 0 and len(NUMBER.findall(text or "")) <= words


def main_results(pkg) -> list:
    """The results this study is judged on, as the row that sets it beside prior studies gives
    them: the primary comparisons of its confirmatory analyses (a lead of the development rows is
    not the study's result: an outside review of the C01 paper found the row quoting it), else its
    first primary comparison."""
    confirmatory = {a.analysis_id for a in pkg.analyses() if a.analysis_class == "confirmatory"}
    primary = [c for c in pkg.results.comparisons if c.role == "primary" and c.estimate is not None]
    return [c for c in primary if c.analysis_id in confirmatory] or primary[:1]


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
    result = (
        "; ".join(
            f"{c.label}: {_signed(c.estimate, c, pkg)}"
            + (
                f" (95% interval {_plain(c.ci_low, c, pkg)} to {_plain(c.ci_high, c, pkg)})"
                if c.ci_low is not None and c.ci_high is not None
                else ""
            )
            for c in main_results(pkg)
        )
        or NOT_REPORTED
    )
    data = data_named(pkg) or NOT_REPORTED
    split = pkg.design.randomization.method if pkg.design.randomization else NOT_REPORTED
    # The outcome as the Data section says it, when the data alone fix it.
    from logos_writing.verbalize import _binary_outcome

    outcomes = [
        f"{classes[0]} against {classes[1]}" + (f" ({d.name})" if several(pkg) else "")
        for d in (pkg.provenance.data if several(pkg) else pkg.provenance.data[:1])
        if (classes := _binary_outcome(d))
    ]
    rows.append(
        [
            THIS_STUDY,
            data,
            spec.population or NOT_REPORTED,
            "; ".join(outcomes) or NOT_REPORTED,
            _measures(pkg, primary),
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
