"""Every number in a text the agent writes should be a number of the objects the text rests on.

A number in the text matches a known number when it is that number rounded to the decimals the
text writes (53.16 or 53,16 for 53.157) or, a whole number, to its last figure before the zeros
(17,900 for 17,897: three figures at least), or the same as a percentage (12% or 12.0% for a
share of 0.12). Thousands may be marked with commas or dots (1,917,000 or 32.950.000). Numbers
inside a word (``x2``, ``age_65``) are names, not numbers. ``unknown`` lists the numbers of the
text that match nothing. They do not refuse the text: ``warn`` records them beside it
(``NumberWarning``). Only a chart that draws such a number is refused."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from logos_data.objects import NumberWarning, Stored
from logos_data.record import StudyRecord

NUMBER = re.compile(
    r"(?<![\w.,])[-+]?(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:[eE][-+]?\d+)?%?(?![\w])"
)


def known(*sources: Any) -> list[float]:
    """The numbers of ``sources``: every int and float in them, and the numbers written in their
    strings (a document's text holds its own numbers)."""
    found: list[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, int | float):
            if math.isfinite(node):
                found.append(float(node))
        elif isinstance(node, str):
            found.extend(v for token in NUMBER.findall(node) for v in _readings(token))
        elif isinstance(node, dict):
            for key, value in node.items():
                walk(value)
                if key == "alpha" and isinstance(value, float):
                    found.append(1 - value)  # the level of the ranges read by it
        elif isinstance(node, Iterable):
            for value in node:
                walk(value)

    for source in sources:
        walk(source)
    return found


def _readings(token: str) -> list[float]:
    """The values a written number may mean."""
    return [value for value, _ in _read(token)]


def _read(token: str) -> list[tuple[float, int]]:
    """The values a written number may mean, each with the decimals it is written to. Several
    marks: the last is the decimal one when it differs from the others or is not followed by three
    digits (``1,917.5``, ``1.917,5``), else all mark thousands (``1,917,000``, ``32.950.000``).
    One mark: a comma or a dot is a decimal mark, or a thousands mark when three digits follow
    (``32.950`` in Vietnamese is 32950)."""
    body = token.rstrip("%")
    exponent = re.search(r"[eE][-+]?\d+$", body)
    tail = exponent.group(0) if exponent else ""
    body = body[: len(body) - len(tail)]
    marks = re.findall(r"[.,]", body)
    parts = re.split(r"[.,]", body)
    if not marks:
        texts = [(body, 0)]
    elif len(marks) == 1:
        texts = [(f"{parts[0]}.{parts[1]}", len(parts[1]))]
        if len(parts[1]) == 3 and len(parts[0].lstrip("+-")) <= 3:
            texts.append((parts[0] + parts[1], 0))
    elif len(set(marks)) == 1 and len(parts[-1]) == 3:
        texts = [("".join(parts), 0)]
    else:
        texts = [("".join(parts[:-1]) + "." + parts[-1], len(parts[-1]))]
    readings = []
    for text, places in texts:
        try:
            readings.append((float(text + tail), places))
        except ValueError:
            continue
    return readings


def _matches(token: str, values: list[float]) -> bool:
    percent = token.endswith("%")
    for written, places in _read(token):
        whole = str(abs(int(written))) if not places else ""
        zeros = min(len(whole) - len(whole.rstrip("0")), max(len(whole) - 3, 0))
        tolerance = 0.5 * 10 ** (zeros - places) + 1e-9
        for v in values:
            # a whole number is no rounding of a value below one: "1 column" is a count, never
            # a strength of 0.71
            if not places and not percent and abs(v) < 1 and v != round(v):
                continue
            if abs(written - v) <= tolerance * max(1.0, abs(v) * 1e-12):
                return True
            if percent and abs(written - v * 100) <= tolerance:
                return True
    return False


def unknown(text: str | None, *sources: Any) -> list[str]:
    """The numbers written in ``text`` that no number of ``sources`` gives."""
    values = known(*sources)
    return [token for token in NUMBER.findall(text or "") if not _matches(token, values)]


def warn(record: StudyRecord, about: Stored, strange: list[str]) -> None:
    """Record the numbers of ``about``'s text that nothing it is based on gives."""
    if strange:
        record.append(
            NumberWarning(about=about.id, numbers=strange, based_on=[about.id, *about.based_on])
        )
