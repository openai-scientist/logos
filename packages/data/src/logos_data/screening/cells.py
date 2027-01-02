"""What the cells of one column show as the file gave them: an infinite number, numbers and words
in one column, a character no text holds, a string far longer than the others. Each check counts
cells and names only the column."""

from __future__ import annotations

from typing import Any

import pandas as pd

from logos_data.harmonise import numbers_of
from logos_data.masks import MISSING_WORDS
from logos_data.screening.model import Found, Hit, Table, shown_share


def _cells(table: Table, column: str) -> pd.Series:
    """The filled cells of ``column`` as stripped text, without a missing word: those are reported
    as what they are."""
    text = table.raw[column].dropna().astype("string").str.strip()
    return text[(text != "") & ~text.str.lower().isin(MISSING_WORDS)]


def mixed_types(table: Table) -> list[Found]:
    """Each column whose cells are both numbers and words, with how many are of the rarer kind. A
    column of mostly words with more than ``max_levels`` distinct cells is free text, and is not
    read. Words among numbers are named with their rows, in whatever language, from ``min_cell``
    rows on: what one means is for its reader to say."""
    a = table.args
    found: list[Found] = []
    for column in [*table.numeric, *table.categorical]:
        text = _cells(table, column)
        number = numbers_of(text).notna()
        numbers = int(number.sum())
        words = len(text) - numbers
        if words > numbers and text.nunique() > a.max_levels:
            continue  # free text: a number is one more thing someone typed
        minority = min(numbers, words)
        if minority:
            share = shown_share(minority, len(text), a.min_cell)
            counts: dict[str, Any] = {"n_rows": len(text), "n_minority": minority}
            held = text[~number].value_counts()
            if words < numbers and (named := held[held >= a.min_cell].to_dict()):
                counts["levels"] = {str(word): int(n) for word, n in named.items()}
            found.append(Hit([column], counts, {"name": "minority_share", "value": share}))
    return found
