"""What the cells of one column show as the file gave them: an infinite number, numbers and words
in one column, a character no text holds, a string far longer than the others. Each check counts
cells and names only the column."""

from __future__ import annotations

import pandas as pd

from logos_data.harmonise import numbers_of
from logos_data.masks import MISSING_TOKENS, coded_cells
from logos_data.screening.model import Found, Hit, Table, shown_share


def _cells(table: Table, column: str) -> pd.Series:
    """The filled cells of ``column`` as stripped text, without a declared missing code or a
    missing token: those are reported as what they are."""
    raw = table.raw[column]
    kept = raw[raw.notna() & ~coded_cells(raw, table.args.missing_codes.get(column, []))]
    text = kept.astype("string").str.strip()
    return text[(text != "") & ~text.isin(MISSING_TOKENS)]


def mixed_types(table: Table) -> list[Found]:
    """Each measured column whose cells are both numbers and words, the rarer kind holding at least
    ``min_cell`` cells; numbers among words also ``mixed_type_min_share`` of the cells. A word in a
    column of numbers is a value every number check drops without a word (a decimal comma), so no
    share hides it. A column of mostly words with more than ``max_levels`` distinct cells is free
    text, and is not read."""
    a = table.args
    found: list[Found] = []
    for column in [*table.numeric, *table.categorical]:
        text = _cells(table, column)
        numbers = int(numbers_of(text).notna().sum())
        words = len(text) - numbers
        if words > numbers and text.nunique() > a.max_levels:
            continue  # free text: a number is one more thing someone typed
        minority = min(numbers, words)
        rare = words < numbers or minority / len(text) >= a.mixed_type_min_share
        if minority >= a.min_cell and rare:
            share = shown_share(minority, len(text), a.min_cell)
            counts = {"n_rows": len(text), "n_minority": minority}
            found.append(Hit([column], counts, {"name": "minority_share", "value": share}))
    return found
