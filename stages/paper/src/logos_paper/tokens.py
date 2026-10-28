"""The tokens of a manuscript text, and the checks every text written by a model passes.

A model never types a number, a reference number or a figure number. It writes a token and code
renders it:

    {{ref:H1.estimate}}       a number of the facts table
    {{cite:c3}}               a card of the Literature Base
    {{cite:c3#effect1}}       ... and the quote of that card that supports the sentence
    {{claim:H1}}              the sentence states the result of H1 (a hypothesis, an experiment
                              such as H1-fork-1, or a candidate such as C1)
    {{point:L2}}              the sentence covers a required point (a limitation, a checklist
                              item); it renders as nothing
    {{fig:F2}} {{tab:T1}}     a figure or a table of the pack

A digit outside a token is refused, except a year (1900 to 2099), a plan identifier (H1, H1-main,
C1) and an item or a section number written after its word ("item 13", "section 4")."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

KINDS = ("ref", "cite", "claim", "point", "fig", "tab")
TOKEN = re.compile(r"\{\{(ref|cite|claim|point|fig|tab):([^{}\s]+)\}\}")
_ANY_BRACES = re.compile(r"\{\{|\}\}")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*|[\u00bc-\u00be\u2150-\u215e\u00b9\u00b2\u00b3\u2070-\u2079]")
_YEAR = re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?![\d%]|[.,]\d)")
_PLAN_ID = re.compile(r"(?<![A-Za-z0-9])[HC]\d+(?:-[a-z]+(?:-[a-z]+)*(?:-\d+)?)?(?![A-Za-z0-9])")
_ITEM_NO = r"\d+[a-e]?(?:\.\d+)?"
_NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundreds?|thousands?|millions?|dozens?|twice|thrice|double[ds]?|"
    r"triple[ds]?|quadruple[ds]?|half|halved|quarter|third|"
    r"(?:two|three|four|five|six|seven|eight|nine|ten|hundred|thousand)fold)\b(?!-)"
)
_NUMBERED = re.compile(
    rf"\b(?:item|section)\s+{_ITEM_NO}|\b(?:items|sections)\s+{_ITEM_NO}"
    rf"(?:\s*(?:,|and|to)\s*{_ITEM_NO})*"
)
#: Markup a manuscript text may not hold: code renders tables, images, links and every format.
_MARKUP = (
    ("<", "HTML"),
    ("\\", "a backslash (LaTeX)"),
    ("![", "an image"),
    ("](", "a link"),
    ("|", "a table"),
    ("$", "a formula"),
)
_ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "vs.", "cf.", "approx.", "Fig.", "No.")
#: A sentence ends at . ! or ? before a space and a capital, an opening mark or a token (a
#: protected token is a placeholder that starts with a NUL).
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z{(\"'\x00])")


@dataclass(frozen=True)
class Token:
    kind: str
    value: str  # the id, or ``card#quote`` for a cite

    @property
    def card(self) -> str:
        return self.value.partition("#")[0]

    @property
    def quote(self) -> str | None:
        return self.value.partition("#")[2] or None


@dataclass
class Sentence:
    text: str  # with its tokens
    tokens: list[Token] = field(default_factory=list)

    @property
    def plain(self) -> str:
        """The words of the sentence with every token removed, lower case."""
        return " ".join(TOKEN.sub(" ", self.text).split()).lower()

    def of(self, kind: str) -> list[str]:
        return [t.value for t in self.tokens if t.kind == kind]


def tokens(text: str) -> list[Token]:
    return [Token(m[1], m[2]) for m in TOKEN.finditer(text)]


def _protect(text: str) -> tuple[str, list[str]]:
    """The text with each token and abbreviation replaced by a placeholder without a full stop,
    so a sentence never ends inside one."""
    kept: list[str] = []

    def keep(match: re.Match[str] | str) -> str:
        kept.append(match if isinstance(match, str) else match[0])
        return f"\x00{len(kept) - 1}\x00"

    text = TOKEN.sub(keep, text)
    for abbreviation in _ABBREVIATIONS:
        text = text.replace(abbreviation, keep(abbreviation))
    return text, kept


def _restore(text: str, kept: list[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m[1])], text)


def sentences(text: str) -> list[Sentence]:
    """The sentences of a text: paragraphs, list items and headings end a sentence too."""
    found: list[Sentence] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|#{1,6})\s)", text):
        protected, kept = _protect(" ".join(block.split()))
        for part in _SENTENCE_END.split(protected):
            part = _restore(part, kept).strip()
            if part:
                found.append(Sentence(part, tokens(part)))
    return found


def plan_ids(text: str) -> list[str]:
    """The plan identifiers (H1, H1-fork-1, C1) a text names outside its tokens."""
    return list(dict.fromkeys(_PLAN_ID.findall(TOKEN.sub(" ", text))))


def unreferenced_numbers(text: str, years: Collection[str] | None = None) -> list[str]:
    """The numbers of ``text`` that are not inside a token and not an allowed kind of number. A
    year is allowed when it is one of ``years`` (any year when ``years`` is None)."""
    bare = TOKEN.sub(" ", text)
    bare = _NUMBERED.sub(" ", bare)
    bare = _PLAN_ID.sub(" ", bare)
    bare = _YEAR.sub(lambda m: " " if years is None or m[0] in years else m[0], bare)
    return _NUMBER.findall(bare)


def number_words(text: str) -> list[str]:
    """Counts and ratios written as words ("three", "twice", "half"), which no token prints."""
    return [m[0] for m in _NUMBER_WORDS.finditer(TOKEN.sub(" ", text).lower())]


def markup_problems(text: str) -> list[str]:
    found = [f"it holds {what}" for mark, what in _MARKUP if mark in TOKEN.sub(" ", text)]
    if _ANY_BRACES.search(TOKEN.sub(" ", text)):
        found.append(
            "it holds a malformed token: write {{kind:id}} with kind one of " + ", ".join(KINDS)
        )
    return found


def unknown(found: Iterable[Token], known: dict[str, set[str]]) -> list[str]:
    """Tokens whose id is not among ``known[kind]``; a cite is checked by its card here."""
    problems: list[str] = []
    for token in found:
        value = token.card if token.kind == "cite" else token.value
        if value not in known.get(token.kind, set()):
            problems.append(f"{{{{{token.kind}:{token.value}}}}} is not known")
    return list(dict.fromkeys(problems))
