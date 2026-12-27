"""The report as a person reads it: the ids that place a result inside the platform are left to
the files beside it (``readings.json``, ``protocols/``), and the text says what they stand for.

Only the copy that goes into the package passes here. The reviewer reads the report with its ids,
as a point is kept under the id of what it is about."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from management.workspace import plain

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
#: the id a hypothesis has when the study gave it no short name such as "H1"
_MADE_ID = re.compile(r"hypothesis-[0-9a-f]{8,}")
_SEAL = re.compile(
    r"(?:units_kept_together: )?a seal over rows that repeat a unit \(([^)]*)\): rows of one unit "
    r"are on both sides; seal by_group on the unit to confirm"
)

_COMPARED = re.compile(r"^(\w+) minus (\w+) in (\w+)")


def readable(
    text: str,
    *,
    members: Sequence[Mapping[str, Any]],
    questions: Mapping[str, str],
    items: Mapping[str, str],
    columns: Iterable[str] = (),
) -> str:
    """``text`` without the platform's ids. ``members``: the family's, each with its ``member``
    and ``design_id``; ``questions``: the whole hypothesis of each design; ``items``: what each
    result (by its key) compares; ``columns``: names of the table, left as they are."""
    text = text.replace("What each stage handed on", "What each stage handed off")
    text = re.sub(rf"Data version {_UUID}", "The published version of the data", text)
    # a title stored cut is said whole
    for full in questions.values():
        text = re.sub(
            r"([^|*\n]{20,}?)[ ]*(?:…|\.\.\.)(?=[ ]*(?:\||$))",
            lambda m, full=full: _completed(m, full),
            text,
            flags=re.M,
        )
    for path in sorted(items, key=len, reverse=True):
        text = text.replace(path, items[path])
    text = _models(text, items.values(), set(columns))
    made = [m for m in members if _MADE_ID.fullmatch(str(m["member"]))]
    alone = len(members) == 1
    taken = {str(m["member"]) for m in members}
    for at, m in enumerate(members, 1):
        member, design = str(m["member"]), str(m["design_id"])
        if m in made:
            tag = "" if alone else next(
                t for t in (f"H{at}", f"Hypothesis {at}") if t not in taken
            )  # fmt: skip
            text = _named(text, member, tag)
        # the plan's own line keeps the id: the files of the package are named by it
        text = re.sub(
            r"^(?!- Design: )(.*)$",
            lambda line, design=design: line[1].replace(design, "the plan"),
            text,
            flags=re.M,
        )
    text = re.sub(r"\bnoted, on (\d+)(?=[:,])", r"noted, on the assistant's analysis #\1", text)
    text = _SEAL.sub(
        r"rows with the same \1 are both in the rows kept aside and in the others; to confirm, "
        r"keep aside every row of a \1 together",
        text,
    )
    return "\n".join(plain.say(line, columns=columns) for line in text.split("\n"))


def _models(text: str, items: Iterable[str], columns: set[str]) -> str:
    """The models and the metric of the comparisons in words: "random_forest minus
    linear_regression in mae" is "random forest minus linear regression in MAE"."""
    found = [m for m in map(_COMPARED.match, items) if m]
    for metric in {m[3] for m in found if m[3].isalpha() and len(m[3]) <= 5}:
        text = re.sub(rf"(\w+ minus \w+ in ){metric}\b", rf"\g<1>{metric.upper()}", text)
    for model in {x for m in found for x in (m[1], m[2]) if "_" in x} - columns:
        said = model.replace("_", " ")
        # the first word of a cell or of a line is a name standing alone
        text = re.sub(
            rf"(^|\| ){model}\b", lambda m, s=said: m[1] + plain.capital(s), text, flags=re.M
        )
        text = re.sub(rf"(?<![\w/.`-]){model}(?![\w/.`-])", said, text)
    return text


def _completed(cut: re.Match[str], full: str) -> str:
    said = cut[1]
    # "H1: " or an id may stand before the words of the hypothesis
    start = max(said.rfind(": ") + 2 if ": " in said else 0, len(said) - len(said.lstrip()))
    words = said[start:].strip()
    return said[:start] + full if len(words) >= 20 and full.startswith(words) else cut[0]


def _named(text: str, member: str, tag: str) -> str:
    """The id of a hypothesis as its ``tag``; with one hypothesis (no tag) the text need not name
    it again on every line."""
    if tag:
        return text.replace(f"{tag}: {member}", tag).replace(member, tag)
    text = text.replace(f"\n_{member}_\n", "\n")
    text = re.sub(
        rf"^\*\*{member}\*\* \(([^)]*)\): ",
        lambda m: f"_{plain.capital(m[1])}:_ ",
        text,
        flags=re.M,
    )
    text = re.sub(rf"^(- ){member}: (.)", lambda m: m[1] + m[2].upper(), text, flags=re.M)
    text = re.sub(rf"(?<!\bon ){member}: ", "", text).replace(
        f"| {member} on the ", "| The test on the "
    )
    text = text.replace(f"({member}, ", "(")
    return text.replace(f"| {member} |", "| The hypothesis |").replace(member, "the hypothesis")
