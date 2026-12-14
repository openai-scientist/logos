"""What the cells of one column show as the file gave them: an infinite number, numbers and words
in one column, a character no text holds, a string far longer than the others. Each check counts
cells and names only the column."""

from __future__ import annotations

import numpy as np
import pandas as pd

from logos_data.harmonise import numbers_of
from logos_data.masks import MISSING_TOKENS, coded_cells
from logos_data.screening.model import Found, Hit, Table, shown_share

#: Control characters other than tab and line ends, a zero-width space, a byte order mark inside
#: a cell and the character an encoder leaves in place of a byte it could not read. A zero-width
#: joiner is not one of them: emoji and several scripts need it.
_NOT_PRINTED = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​  ﻿�]"


def _cells(table: Table, column: str) -> pd.Series:
    """The filled cells of ``column`` as stripped text, without a declared missing code or a
    missing token: those are reported as what they are."""
    raw = table.raw[column]
    kept = raw[raw.notna() & ~coded_cells(raw, table.args.missing_codes.get(column, []))]
    text = kept.astype("string").str.strip()
    return text[(text != "") & ~text.isin(MISSING_TOKENS)]


def infinite_values(table: Table) -> list[Found]:
    """Each numeric column with an infinite cell: the checks read it as missing, so it would vanish
    from every count without a word."""
    found: list[Found] = []
    for column in table.numeric:
        numbers = numbers_of(_cells(table, column)).to_numpy(dtype=float)
        infinite = int(np.isinf(numbers).sum())
        if infinite:
            share = shown_share(infinite, len(numbers), table.args.min_cell)
            counts = {"n_rows": len(numbers), "n_infinite": infinite}
            found.append(Hit([column], counts, {"name": "infinite_share", "value": share}))
    return found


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


def unusual_text(table: Table) -> list[Found]:
    """Each text column with a cell that holds a character no text holds; and each coded text
    column, of at most ``max_levels`` distinct cells, with a cell longer than
    ``long_text_min_chars`` and ``long_text_ratio`` times the median length of the column and that
    fewer than ``min_cell`` cells repeat, since a long answer many give is a label. The lengths of
    free text vary without saying anything."""
    a = table.args
    found: list[Found] = []
    for column in table.categorical:
        text = _cells(table, column)
        if text.empty:
            continue
        # read before stripping: some control characters count as white space
        unstripped = table.raw[column].loc[text.index].astype("string")
        control = int(unstripped.str.contains(_NOT_PRINTED, regex=True).sum())
        lengths = text.str.len()
        limit = max(a.long_text_min_chars, a.long_text_ratio * float(lengths.median()))
        repeats = text.map(text.value_counts())
        rare_long = (lengths > limit) & (repeats < a.min_cell)
        long = int(rare_long.sum()) if text.nunique() <= a.max_levels else 0
        if control or long:
            share = shown_share(control + long, len(text), a.min_cell)
            counts = {"n_rows": len(text), "n_control": control, "n_long": long}
            found.append(Hit([column], counts, {"name": "unusual_share", "value": share}))
    return found
