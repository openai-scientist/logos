"""Opening questions for a table, from its column names alone: no row is read for them."""

from __future__ import annotations

import re
from collections.abc import Sequence

_IDENTIFIER = re.compile(
    r"(^|_)(id|ids|uuid|guid|key|hash|code|zip|postcode|index|url|email|phone)(_|$)"
)
_DATE = re.compile(r"(^|_)(date|time|timestamp|datetime|at|on|day|month|year|week|quarter)$")
_MEASURE = re.compile(
    r"(^|_)(amount|price|value|cost|revenue|sales|income|salary|profit|total|sum|count|qty|quantity|"
    r"number|rate|ratio|percent|percentage|pct|score|rating|age|weight|height|length|width|size|"
    r"duration|days|hours|minutes|distance|temperature|freight|balance|payment)(_|$)"
)
#: What splits a table into groups, the ones with few values first.
_GROUPS = (
    re.compile(r"(^|_)(status|type|category|class|segment|channel|gender|sex|group|level|tier)$"),
    re.compile(r"(^|_)(state|region|country|department|sector|product|brand)$"),
    re.compile(r"^(is|has|was)_|(^|_)flag$"),
)
MOST = 3


def _plain(name: str) -> str:
    """``orderStatus`` and ``Order Status`` read as ``order_status``."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    return re.sub(r"[^a-z0-9]+", "_", words).strip("_")


def for_table(columns: Sequence[str], where: str = "") -> list[str]:
    """At most three questions worth asking first. An identifier is never the subject: its
    distribution says nothing. ``where`` names the table when several are open."""
    useful = [c for c in columns if not _IDENTIFIER.search(_plain(c))]
    dates = [c for c in useful if _DATE.search(_plain(c))]
    groups = [c for kind in _GROUPS for c in useful if kind.search(_plain(c)) and c not in dates]
    groups = list(dict.fromkeys(groups))
    measures = [
        c for c in useful if _MEASURE.search(_plain(c)) and c not in dates and c not in groups
    ]
    asked: list[str] = []
    if measures and groups:
        asked.append(f"How does {measures[0]} differ by {groups[0]}{where}?")
    if groups:
        asked.append(f"How many rows are there for each {groups[0]}{where}?")
    if len(groups) > 1:
        asked.append(f"How does {groups[0]} differ across {groups[1]}{where}?")
    if dates:
        asked.append(f"How does the number of rows change over {dates[0]}{where}?")
    if measures:
        asked.append(f"Are there unusual values in {measures[0]}{where}?")
    rest = [c for c in useful if c not in {*dates, *groups, *measures}]
    asked += [f"How is {c} distributed{where}?" for c in rest[: MOST - len(asked)]]
    return asked[:MOST]


def for_document(filename: str | None, topic: str | None) -> list[str]:
    """Openings for a chosen document, named only when there is more than one to tell apart."""
    name = f"“{filename.rsplit('.', 1)[0]}”" if filename else "this document"
    if topic and topic[1:2].islower():
        # A topic is a label; in a sentence only an acronym or a symbol keeps its capital.
        topic = topic[0].lower() + topic[1:]
    first = (
        f"What does {name} report about {topic}?"
        if topic
        else f"What are the main findings of {name}?"
    )
    return [first, f"What methods does {name} use?", f"What limitations does {name} describe?"]
