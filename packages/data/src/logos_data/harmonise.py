"""Reading the numbers of a column."""

from __future__ import annotations

import re
from collections.abc import Collection

import pandas as pd

_GROUPED = re.compile(r"[-+]?[1-9]\d{0,2}([, \u00a0\u202f'’])\d{3}(?:\1\d{3})*(?:\.\d+)?")
_PLAIN = re.compile(r"[-+]?\d+(?:\.\d+)?")
_EXCHANGED = str.maketrans(".,", ",.")


def as_pointed(text: str, decimal: str) -> str:
    """``text`` with its decimals after a point, whichever mark (``decimal``) it writes them
    with: "3.662,94" under "," is "3,662.94"."""
    return text.translate(_EXCHANGED) if decimal == "," else text


def number_in(text: str, decimal: str = ".") -> float | None:
    """The number a text writes with its decimals after ``decimal`` and, maybe, its thousands
    grouped by the other mark, a space or an apostrophe ("1,879", "3.662,94", "1 200"); None for
    any other text."""
    body = as_pointed(text.strip(), decimal)
    if not (_PLAIN.fullmatch(body) or _GROUPED.fullmatch(body)):
        return None
    return float(re.sub(r"[^-+\d.]", "", body))


def decimal_marks(texts: Collection[str]) -> list[str]:
    """The decimal marks under which a column of distinct texts is all numbers, some with their
    thousands grouped: none when it is no such column, two when the marks give other numbers
    ("1,879" alone is 1879 or 1.879)."""
    if any(re.match(r"[-+]?0\d", t.strip()) for t in texts):
        return []  # zero-padded codes
    read = {m: [number_in(t, m) for t in texts] for m in (".", ",")}
    fit = {m: n for m, n in read.items() if None not in n}
    if not any(_GROUPED.fullmatch(as_pointed(t.strip(), m)) for m in fit for t in texts):
        return []
    return ["."] if len(fit) == 2 and fit["."] == fit[","] else list(fit)


def numbers_of(series: pd.Series) -> pd.Series:
    """``pd.to_numeric(series, errors="coerce")`` with each distinct text read once: a survey
    column holds a few hundred distinct texts over tens of thousands of rows, and a text reads the
    same whatever the cells around it are."""
    if not pd.api.types.is_string_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    codes, texts = pd.factorize(series)
    if len(texts) == 0:
        return pd.to_numeric(series, errors="coerce")
    parsed = pd.to_numeric(pd.Series(texts), errors="coerce")
    return pd.Series(
        parsed.array.take(codes, allow_fill=True), index=series.index, name=series.name
    )
