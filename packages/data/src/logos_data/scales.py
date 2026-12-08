"""A cheap hint at the order of a categorical column, read from its labels alone. Code reads two
kinds of label: a band of numbers ("25-34 years old", "Less than 20 employees", "65 years or
older") and the words of a standard rating scale ("Somewhat trust", "Very unfavorable", "Often").
A label that belongs to no order, such as "Prefer not to say" or "I don't know", stays outside the
order. When any other label cannot be placed, no order is read here. That is not the last word:
the agent proposes an order from its evidence (``structured_text``), and a hint read here (source
``library``) passes the same check as its proposal. No row is read; the labels are the levels the
column lists."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from logos_data.params import Params

#: Labels that answer the question without placing the answer on the scale.
OUTSIDE = re.compile(
    r"prefer not|rather not|don.?t know|do not know|unsure|not sure|no opinion|not applicable|"
    r"^n/?a$|^other\b|refuse|none of the",
    re.IGNORECASE,
)

_NUMBER = r"(\d[\d,]*)"
_LOW_OPEN = re.compile(rf"^(?:under|less than|fewer than|below)\s+{_NUMBER}(?P<rest>.*)$", re.I)
_HIGH_OPEN = re.compile(
    rf"^{_NUMBER}(?P<mid>\s+[a-z]+)?\s*(?:\+|or more|or older|or over|and over|and above|or above)"
    r"(?P<rest>.*)$",
    re.I,
)
_HIGH_WORD = re.compile(rf"^(?:more than|over|above|at least)\s+{_NUMBER}(?P<rest>.*)$", re.I)
_BETWEEN = re.compile(rf"^{_NUMBER}\s*(?:-|–|—|to)\s*{_NUMBER}(?P<rest>.*)$", re.I)
_POINT = re.compile(rf"^{_NUMBER}(?P<rest>(?:\s+[a-z][a-z ]*)?)$", re.I)
_UNIT = re.compile(r"[a-z]+", re.I)
_QUALIFIER = re.compile(r"\b(?:old|or more|or older|or fewer|or less|and over)\b", re.I)


@dataclass(frozen=True)
class Scale:
    """``order`` runs from the lowest level to the highest; ``outside`` are the labels left out of
    it. ``uppers`` holds, for a scale of number bands, the highest number of each band (None for a
    band with no upper end); it is empty for a scale of words."""

    family: str
    order: tuple[str, ...]
    outside: tuple[str, ...]
    uppers: dict[str, int | None] = field(default_factory=dict, compare=False)


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def _unit(rest: str) -> str:
    words = _UNIT.findall(_QUALIFIER.sub(" ", rest))
    return words[0].lower() if words else ""


def band(label: str) -> tuple[int | None, int | None, str] | None:
    """(lowest, highest, unit) of a label that names a band of numbers; None for any other label.
    A band open below has no lowest, one open above no highest."""
    text = label.strip()
    for pattern, kind in (
        (_LOW_OPEN, "low"),
        (_HIGH_OPEN, "high"),
        (_HIGH_WORD, "high"),
        (_BETWEEN, "between"),
        (_POINT, "point"),
    ):
        match = pattern.match(text)
        if match is None:
            continue
        mid = match.groupdict().get("mid") or ""
        unit = _unit(f"{mid} {match.group('rest')}")
        first = _int(match.group(1))
        if kind == "low":
            return None, first - 1, unit
        if kind == "high":
            return first, None, unit
        if kind == "between":
            second = _int(match.group(2))
            return (first, second, unit) if first <= second else None
        return first, first, unit
    return None


def _interval_scale(labels: Sequence[str], least: int) -> Scale | None:
    outside = tuple(sorted(x for x in labels if OUTSIDE.search(x)))
    bands = {x: band(x) for x in labels if x not in outside}
    if len(bands) < least or any(band is None for band in bands.values()):
        return None
    if len({band[2] for band in bands.values() if band}) != 1:
        return None
    infinity = float("inf")
    ranked = sorted(
        bands.items(),
        key=lambda item: (
            -infinity if item[1][0] is None else item[1][0],
            infinity if item[1][1] is None else item[1][1],
        ),
    )
    for (_, before), (_, after) in zip(ranked, ranked[1:], strict=False):
        if before[1] is None or after[0] is None or before[1] > after[0]:
            return None
    return Scale(
        "interval",
        tuple(label for label, _ in ranked),
        outside,
        {label: band[1] for label, band in ranked},
    )


#: Standard rating scales, each from the lowest position to the highest; the set at a position
#: holds the labels that stand there.
_LIKERT: dict[str, tuple[frozenset[str], ...]] = {
    "agreement": (
        frozenset({"strongly disagree", "highly disagree"}),
        frozenset({"disagree", "somewhat disagree", "slightly disagree"}),
        frozenset({"neither agree nor disagree", "neutral"}),
        frozenset({"agree", "somewhat agree", "slightly agree"}),
        frozenset({"strongly agree", "highly agree"}),
    ),
    "trust": (
        frozenset({"highly distrust", "strongly distrust"}),
        frozenset({"distrust", "somewhat distrust"}),
        frozenset({"neither trust nor distrust", "neutral"}),
        frozenset({"trust", "somewhat trust"}),
        frozenset({"highly trust", "strongly trust"}),
    ),
    "favourability": (
        frozenset({"very unfavorable", "very unfavourable"}),
        frozenset({"unfavorable", "unfavourable", "somewhat unfavorable"}),
        frozenset({"indifferent", "neutral", "neither favorable nor unfavorable"}),
        frozenset({"favorable", "favourable", "somewhat favorable"}),
        frozenset({"very favorable", "very favourable"}),
    ),
    "satisfaction": (
        frozenset({"very dissatisfied", "highly dissatisfied"}),
        frozenset({"dissatisfied", "slightly dissatisfied", "somewhat dissatisfied"}),
        frozenset({"neither satisfied nor dissatisfied", "neutral"}),
        frozenset({"satisfied", "slightly satisfied", "somewhat satisfied"}),
        frozenset({"very satisfied", "highly satisfied"}),
    ),
    "frequency": (
        frozenset({"never"}),
        frozenset({"rarely", "seldom"}),
        frozenset({"sometimes", "occasionally"}),
        frozenset({"often", "frequently"}),
        frozenset({"always"}),
    ),
}


def _likert_scale(labels: Sequence[str], least: int) -> Scale | None:
    outside = tuple(sorted(x for x in labels if OUTSIDE.search(x)))
    inside = [x for x in labels if x not in outside]
    if len(inside) < least:
        return None
    for family, positions in _LIKERT.items():
        where = {
            x: next((i for i, words in enumerate(positions) if x.strip().lower() in words), None)
            for x in inside
        }
        if any(i is None for i in where.values()) or len(set(where.values())) != len(inside):
            continue
        return Scale(family, tuple(sorted(inside, key=lambda x: where[x] or 0)), outside)
    return None


def read_scale(labels: Sequence[str], *, p: Params | None = None) -> Scale | None:
    """The order of a column whose levels are ``labels``, or None when its labels do not name one
    standard order. One label that cannot be placed and is not a refusal leaves the column alone.
    An order needs at least ``p.scale_min_levels`` levels."""
    least = (p or Params()).scale_min_levels
    levels = list(dict.fromkeys(str(x) for x in labels))
    return _interval_scale(levels, least) or _likert_scale(levels, least)
