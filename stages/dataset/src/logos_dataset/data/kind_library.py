"""The library of kinds of a column: the closed list a model names a kind from, and the limits code
keeps for each, with where each limit comes from. A model never gives a limit; ``kinds.py`` checks
that a named kind fits the data and applies its limits."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

Holds = Literal["number", "text", "date", "any"]


@dataclass(frozen=True)
class Kind:
    name: str
    meaning: str  # what the kind is, in the words the model reads
    holds: Holds
    low: float | None = None
    high: float | None = None
    source: str = ""  # where the limits come from


def _year() -> int:
    return datetime.now(UTC).year


#: The closed list of kinds. Only a kind with a limit can change a value.
KINDS: tuple[Kind, ...] = (
    Kind(
        "age_years",
        "the age of a person in years",
        "number",
        0,
        125,
        "no person is verified to have lived past 122 years (Robine and Allard, The oldest "
        "human, Science 279:1834, 1998)",
    ),
    Kind(
        "percent",
        "a share of a whole in percent",
        "number",
        0,
        100,
        "a share of a whole is never negative and never more than the whole, 100 percent",
    ),
    Kind(
        "proportion",
        "a share of a whole between 0 and 1",
        "number",
        0,
        1,
        "a share of a whole is never negative and never more than the whole, 1",
    ),
    Kind(
        "calendar_year",
        "a year of the calendar, such as 2019",
        "number",
        None,
        None,  # the year of the run, set when the kind is judged
        "a year later than the year of the run has not happened yet",
    ),
    Kind("count", "a count of things or events", "number", 0, None, "a count is never negative"),
    Kind("money", "an amount of money", "number"),
    Kind("rating", "a rating on a scale of a few points, such as 1 to 5", "number"),
    Kind("ordered_labels", "text labels with an order, such as 'Less than 1 year'", "text"),
    Kind("date", "a calendar date", "date"),
    Kind("country", "a country or a country code", "text"),
    Kind("identifier", "a code that names a row or a unit", "any"),
    Kind("other", "none of the kinds above", "any"),
)
BY_NAME = {k.name: k for k in KINDS}
NAMES = tuple(BY_NAME)


def limits_of_kind(kind: Kind) -> tuple[float | None, float | None]:
    if kind.name == "calendar_year":
        return None, _year()
    return kind.low, kind.high


def prompt_list() -> str:
    """The kinds as the model reads them."""
    return "; ".join(f"{k.name} ({k.meaning})" for k in KINDS)
