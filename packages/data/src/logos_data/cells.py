"""Which cells hold a named class, which rows a filter keeps and which rows are one unit. A class
is named in text and its column may store numbers, and one blank cell makes whole numbers decimal:
``1``, ``1.0`` and ``"1"`` are one class everywhere."""

from __future__ import annotations

import operator

import numpy as np
import pandas as pd


# The sandbox's harness holds the same function, word for word, as it imports nothing of ours
# (stages/execution/tests/test_known_truth.py keeps the two alike).
def is_class(column, named):
    """The cells that hold the class ``named``, as the number it writes or as text without its
    edge spaces; a blank cell holds none."""
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        try:
            return (column.astype(float) == float(named)).to_numpy(dtype=bool)
        except (TypeError, ValueError):
            pass
    same = column.astype(str).str.strip() == str(named).strip()
    return (same & column.notna()).to_numpy(dtype=bool)


OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
       ">": operator.gt, ">=": operator.ge}  # fmt: skip


def keeps(table, filters):
    """The rows every filter of a plan keeps. A blank cell satisfies none but ``is_missing``, not
    ``!=`` or ``not_in`` either; a size may come as text ("5")."""
    keep = np.ones(len(table), dtype=bool)
    for f in filters:
        column, value = table[f.column], f.value
        keep &= (column.isna() if f.op == "is_missing" else column.notna()).to_numpy()
        if f.op in ("in", "not_in"):
            keep &= column.isin(value).to_numpy() == (f.op == "in")
        elif f.op in OPS:
            if f.op[0] in "<>":
                column, value = pd.to_numeric(column, errors="coerce"), float(value)
            keep &= OPS[f.op](column, value).fillna(False).to_numpy(dtype=bool)
    return keep


# The harness holds these two word for word as well.
def together(table, by):
    """Which rows depend on each other, as a code for each row: those that share a value of any
    column of ``by``, or are joined through others that do. Where one unit holds another (patients
    in wards) that is the one that holds; a blank id is shared with no row."""
    group = np.arange(len(table))
    codes = [pd.factorize(table[c])[0] for c in by]
    while True:
        before = group
        for code in codes:
            known = code >= 0
            if known.any():
                least = np.full(code.max() + 1, len(table))
                np.minimum.at(least, code[known], group[known])
                group = np.where(known, np.minimum(group, least[code]), group)
        group = group[group]  # a row follows the row it was joined to
        if (group == before).all():
            return pd.factorize(group)[0]


def ids(table, by):
    """The columns ``by`` as names of units: a text is read without its edge spaces, so ``12`` and
    ``12 `` are one unit, and an empty text is a blank, which names none."""
    out = {}
    for c in by:
        cells = table[c]
        if pd.api.types.is_string_dtype(cells) or cells.dtype == object:
            text = cells.astype("string").str.strip()
            cells = text.where(text != "")
        out[c] = cells
    return pd.DataFrame(out, index=table.index)


def unit_columns(table, by, as_one):
    """The columns that name the units: ``by`` of ``table`` or, where those name one unit
    together (``as_one``), one column that holds it, blank where any of them is."""
    table = ids(table, by)
    if not as_one or len(by) < 2:
        return table
    codes = table.groupby(by, sort=False).ngroup().astype("float64")
    known = table[by].notna().all(axis=1)
    return pd.DataFrame({" with ".join(by): codes.where(known)}, index=table.index)


def unit_codes(table, by):
    """The independent units of the rows, as ``{name: a code for each row}``. One entry when the
    units lie inside each other: the one that holds the others. Else one for each column, for the
    rows depend on each other through every one of them. A row with a blank id is its own unit."""
    joined = together(table, by)
    for c in by:
        named = pd.DataFrame({"unit": joined, "id": pd.factorize(table[c])[0]})
        if named[named["id"] >= 0].groupby("unit")["id"].nunique().max() == 1:
            return {c: joined}
    alone = np.arange(len(table)) + len(table)
    codes = {c: pd.factorize(table[c])[0] for c in by}
    return {c: np.where(code < 0, alone, code) for c, code in codes.items()}


def main_unit(codes):
    """The one unit a split keeps whole and a count names: of several, the one with the fewest."""
    return min(codes, key=lambda c: len(np.unique(codes[c])))
