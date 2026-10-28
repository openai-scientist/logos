"""The sections the Scribe writes, what each must hold, and the checks of one section's text.

A text is refused (not stored) when it breaks provenance or a verdict: markup, an unknown token,
a digit typed outside a token, a quote id the card does not have, a strength word its claim does
not allow. Coverage that is still missing (a required point, a hypothesis not stated, too few
citations, a length out of range) does not refuse the text: it is stored and its contract item
stays red with the reason."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from logos_paper.checklist import SCRIBE_POINTS
from logos_paper.document import Reference
from logos_paper.facts import Fact
from logos_paper.lexicon import Claim, check_sentence
from logos_paper.limitations import Limitation
from logos_paper.tokens import (
    markup_problems,
    number_words,
    sentences,
    tokens,
    unknown,
    unreferenced_numbers,
)

ABSTRACT_LABELS = ("Background:", "Methods:", "Results:", "Conclusions:")


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    purpose: str
    words: tuple[int, int]
    #: The section states the study's own results: its sentences pass the claims check.
    results_scope: bool = False
    #: Every sentence is about this study (the title): a claim word in it needs its claim.
    about_study: bool = False
    #: Every hypothesis must be stated with its claim token.
    all_hypotheses: bool = False
    #: Only the primary hypothesis must be stated.
    primary_hypothesis: bool = False
    #: The least number of distinct references the section cites when that many are citable.
    min_citations: int = 0
    #: Every limitation must be covered with its point token.
    all_limitations: bool = False
    points: tuple[str, ...] = field(default_factory=tuple)


SECTIONS: tuple[Section, ...] = (
    Section(
        "title",
        "Title",
        "One line that names the exposures, the outcome, the population and the design (a "
        "cross-sectional analysis of survey data), with the data source. Name only what the "
        "records hold: what they lack (dates, a region) belongs in the abstract, not the title.",
        (6, 30),
        about_study=True,
    ),
    Section(
        "abstract",
        "Abstract",
        "A structured abstract with the labels Background:, Methods:, Results:, Conclusions:, in "
        "that order. Results states every hypothesis with its estimate, interval and verdict; "
        "Conclusions is as cautious as the verdicts and the grades.",
        (150, 330),
        results_scope=True,
        all_hypotheses=True,
    ),
    Section(
        "introduction",
        "Introduction",
        "Background and rationale from the literature (cite the cards), the gap this study "
        "addresses, then the objectives and every prespecified hypothesis in plain words, naming "
        "the primary one.",
        (180, 700),
        min_citations=3,
    ),
    Section(
        "results.narrative",
        "Main results",
        "A short narrative of the main results that the tables and figures show: each "
        "hypothesis with its estimate, interval and verdict, in the order of the plan. Point to "
        "the tables and figures with their tokens. Do not repeat the methods.",
        (100, 500),
        results_scope=True,
        all_hypotheses=True,
    ),
    Section(
        "discussion.key",
        "Key results",
        "Summarise the key result of every hypothesis against the objectives, as strongly as its "
        "verdict and grade allow and no more.",
        (80, 350),
        results_scope=True,
        all_hypotheses=True,
    ),
    Section(
        "discussion.limitations",
        "Limitations",
        "Discuss every limitation code found (each L point), its likely direction and size where "
        "the facts allow, and what using data not collected for this question implies "
        "(misclassification, unmeasured confounding, missing data, changing eligibility).",
        (150, 900),
        results_scope=True,
        all_limitations=True,
    ),
    Section(
        "discussion.interpretation",
        "Interpretation",
        "A cautious overall interpretation: the objectives, the limitations, the multiplicity of "
        "analyses and how the results compare with similar studies (cite the cards and the "
        "quotes that support each comparison).",
        (120, 650),
        results_scope=True,
        min_citations=2,
    ),
    Section(
        "discussion.generalisability",
        "Generalisability",
        "To whom the results apply and to whom they may not (the sample, its self-selection, the "
        "survey population, the validation source).",
        (60, 300),
        results_scope=True,
    ),
    Section(
        "conclusion",
        "Conclusion",
        "Two to four sentences: what the study found for the primary hypothesis and what it "
        "means, at the strength of its verdict.",
        (40, 200),
        results_scope=True,
        primary_hypothesis=True,
    ),
)
BY_ID: dict[str, Section] = {
    s.id: Section(**{**s.__dict__, "points": tuple(SCRIBE_POINTS.get(s.id, ()))}) for s in SECTIONS
}


@dataclass(frozen=True)
class Context:
    """What the checks of a section read: every id a token may name."""

    facts: Mapping[str, Fact]
    claims: Mapping[str, Claim]
    references: Mapping[str, Reference]  # by card id
    limitations: Mapping[str, Limitation]
    figures: set[str]
    tables: set[str]
    hypotheses: list[str]
    primary: str
    years: list[str]  # the years the study's records hold

    def citable(self) -> set[str]:
        return {card for card, r in self.references.items() if r.resolved}


def allowed_points(section: Section, context: Context) -> set[str]:
    found = set(section.points)
    if section.all_limitations:
        found |= set(context.limitations)
    return found


def refusals(section: Section, text: str, context: Context) -> list[str]:
    """Why ``text`` may not be stored as ``section``: provenance and verdict problems only."""
    problems = [f"the text {p}" for p in markup_problems(text)]
    found = tokens(text)
    known = {
        "ref": set(context.facts),
        "cite": context.citable(),
        "claim": set(context.claims),
        "point": allowed_points(section, context),
        "fig": context.figures,
        "tab": context.tables,
    }
    problems += unknown(found, known)
    for token in found:
        if token.kind == "cite" and token.card in context.references:
            quote = token.quote
            quotes = context.references[token.card].quotes
            if quote is None:
                problems.append(
                    f"{{{{cite:{token.value}}}}} names no quote; write "
                    f"{{{{cite:{token.card}#<id>}}}} with one of: {', '.join(quotes) or 'none'}"
                )
            elif quote not in quotes:
                problems.append(
                    f"{{{{cite:{token.value}}}}}: the card has no quote {quote!r} "
                    f"(it has {', '.join(quotes) or 'none'})"
                )
        if (
            token.kind == "cite"
            and token.card in context.references
            and not context.references[token.card].resolved
        ):
            problems.append(
                f"{{{{cite:{token.card}}}}}: its DOI did not resolve, so it is not citable"
            )
    numbers = unreferenced_numbers(text, context.years)
    if numbers:
        problems.append(
            "it types the number(s) "
            + ", ".join(dict.fromkeys(numbers))
            + " outside a token; print every number with {{ref:<fact id>}} (plan ids such as H1, "
            "item numbers and the years of the study's records are allowed: "
            + ", ".join(context.years)
            + ")"
        )
    if section.results_scope and (words := number_words(text)):
        problems.append(
            "it writes the count or ratio "
            + ", ".join(f"'{w}'" for w in dict.fromkeys(words))
            + " in words; print counts with {{ref:<fact id>}} and leave out ratios no fact holds"
        )
    for match in _UNIT_AFTER_REF.finditer(text):
        fact = context.facts.get(match[1])
        if fact is not None and fact.text.endswith("%"):
            problems.append(
                f"{{{{ref:{match[1]}}}}} prints '{fact.text}' with its percent sign; drop the "
                f"'{match[2]}' after it"
            )
    for sentence in sentences(text):
        problems += check_sentence(
            sentence, context.claims, context.facts, section.results_scope or section.about_study
        )
    return list(dict.fromkeys(problems))


#: A fact token followed by a percent unit, which a percent fact already prints.
_UNIT_AFTER_REF = re.compile(r"\{\{ref:([^}]+)\}\}\s*(percent|per\s+cent|%)", re.I)


def gaps(section: Section, text: str, context: Context) -> list[str]:
    """What a stored text still lacks: coverage, not provenance."""
    found: list[str] = []
    words = len([w for w in text.split() if not w.startswith("{{")])
    low, high = section.words
    if not low <= words <= high:
        found.append(f"{section.id} has {words} words; it needs {low} to {high}")
    present = {t.value for t in tokens(text) if t.kind == "point"}
    required = set(section.points) | (
        set(context.limitations) if section.all_limitations else set()
    )
    missing = sorted(required - present, key=_natural)
    if missing:
        found.append(f"{section.id} lacks the points " + ", ".join(missing))
    stated = {t.value for t in tokens(text) if t.kind == "claim"}
    wanted = (
        context.hypotheses
        if section.all_hypotheses
        else ([context.primary] if section.primary_hypothesis else [])
    )
    if lacking := [h for h in wanted if h not in stated]:
        found.append(f"{section.id} does not state " + ", ".join(lacking) + " with its claim token")
    cited = {t.card for t in tokens(text) if t.kind == "cite"}
    needed = min(section.min_citations, len(context.citable()))
    if len(cited) < needed:
        found.append(f"{section.id} cites {len(cited)} references; it needs {needed}")
    if section.id == "abstract":
        positions = [text.find(label) for label in ABSTRACT_LABELS]
        if any(p < 0 for p in positions) or positions != sorted(positions):
            found.append(
                "the abstract needs the labels " + ", ".join(ABSTRACT_LABELS) + " in order"
            )
    return found


def _natural(value: str) -> tuple[str, int]:
    head = value.rstrip("0123456789")
    tail = value[len(head) :]
    return (head, int(tail) if tail else 0)
