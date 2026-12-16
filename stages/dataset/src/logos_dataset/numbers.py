"""Every number in a text the agent writes should be a number of the objects the text rests on.

A number in the text matches a known number when it is that number rounded to the decimals the
text writes (53.16 or 53,16 for 53.157), or the same as a percentage (12% or 12.0% for a share of
0.12). Numbers inside a word (``x2``, ``age_65``) are names, not numbers. ``unknown`` lists the
numbers of the text that match nothing. They do not refuse the text: ``warn`` records them beside
it (``NumberWarning``). Only a chart that draws such a number is refused."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from logos_data.objects import NumberWarning, Stored
from logos_data.record import StudyRecord

NUMBER = re.compile(r"(?<![\w.,])[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?%?(?![\w])")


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
            for value in node.values():
                walk(value)
        elif isinstance(node, Iterable):
            for value in node:
                walk(value)

    for source in sources:
        walk(source)
    return found


def _readings(token: str) -> list[float]:
    """The values a written number may mean: a comma is a decimal mark or a thousands mark, and
    so is a dot followed by three digits (``32.950`` in Vietnamese is 32950)."""
    body = token.rstrip("%")
    readings = []
    texts = {body.replace(",", "."), body.replace(",", "")}
    if re.fullmatch(r"[-+]?\d{1,3}\.\d{3}", body):
        texts.add(body.replace(".", ""))
    for text in texts:
        try:
            readings.append(float(text))
        except ValueError:
            continue
    return readings


def _decimals(token: str) -> int:
    body = token.rstrip("%").lstrip("+-")
    mantissa = re.split("[eE]", body)[0]
    for mark in (".", ","):
        if mark in mantissa:
            return len(mantissa.split(mark, 1)[1])
    return 0


def _matches(token: str, values: list[float]) -> bool:
    places = _decimals(token)
    tolerance = 0.5 * 10 ** (-places) + 1e-9
    percent = token.endswith("%")
    for written in _readings(token):
        for v in values:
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
