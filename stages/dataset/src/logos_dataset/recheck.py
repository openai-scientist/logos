"""A finding's own condition, counted again on a table.

The suite says nothing when a column no longer fits a check: after a recode, ``end_codes`` and
``missing_words`` return no finding at all on the column, neither a clear nor a skip. Silence is
then no proof that a step fixed the finding. For the kinds whose condition is a count of rows or
cells, the count itself is taken again on the clean table: the finding is fixed when it is zero.

``recheck(frame, finding)`` gives that count, or None for a kind with no count of its own; a
finding on a column the table no longer holds counts zero (the column was dropped)."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from logos_data.harmonise import numbers_of
from logos_data.masks import MISSING_WORDS, dates_of
from logos_data.objects import Finding
from logos_dataset.profile import declared_mask
from logos_dataset.steps import cell_key

#: The ``basis`` of a finding whose values someone read as no answer of their own
#: (``dictionary.read_levels``), beside the codes a file declares.
READ = "read"

#: Marks a typist leaves at the end or the start of a label. A sign that carries meaning there
#: ("A+", "<5", "-1", ".5") is none of them.
_AFTER, _BEFORE = " .,;:_", " ,;:_"


def as_written(cells: pd.Series) -> pd.Series:
    """Each cell as its own text, a space at its ends included: there two spellings may differ."""
    return cells.astype("string")


def spelled(cell: object) -> str:
    """The key two spellings of one label share: NFC, case folded, white space collapsed, no
    stray mark at its ends. A cell of marks only keeps them."""
    text = " ".join(unicodedata.normalize("NFC", str(cell)).casefold().split())
    return text.rstrip(_AFTER).lstrip(_BEFORE) or text


#: A label is mistyped when another is this many times as common and one slip away from it.
SLIP_RATIO = 20
_SLIP_LETTERS, _SLIP_LABELS = 5, 200  # shortest label read for a slip; most labels compared


def _one_slip(typed: str, meant: str) -> bool:
    """Whether ``typed`` is ``meant`` with two neighbouring letters swapped, one left out or one
    doubled, inside the word. Another letter in one place is no slip: "type a" and "type b"."""
    if len(meant) < _SLIP_LETTERS or typed[:1] != meant[:1] or typed[-1:] != meant[-1:]:
        return False
    if len(typed) == len(meant):
        at = [i for i, (a, b) in enumerate(zip(typed, meant, strict=True)) if a != b]
        return (
            len(at) == 2
            and at[1] == at[0] + 1
            and typed[at[0]] + typed[at[1]] == meant[at[1]] + meant[at[0]]
            and (typed[at[0]] + typed[at[1]]).isalpha()
        )
    short, long = sorted((typed, meant), key=len)
    if len(long) != len(short) + 1:
        return False
    i = next((i for i, a in enumerate(short) if a != long[i]), len(short))
    doubled = long[i] == long[i - 1]
    return long[i].isalpha() and long[i + 1 :] == short[i:] and (len(typed) < len(meant) or doubled)


def one_label(a: str, b: str) -> bool:
    """Whether two labels are spellings of one: alike as read (``spelled``), or one slip apart."""
    a, b = spelled(a), spelled(b)
    return a == b or _one_slip(a, b) or _one_slip(b, a)


def _meant(sizes: pd.Series) -> dict[str, str]:
    """rare label -> the common label it is one slip away from."""
    if len(sizes) > _SLIP_LABELS:
        return {}
    return {
        rare: common
        for rare, n in sizes.items()
        for common, many in sizes.items()
        if many >= SLIP_RATIO * n and _one_slip(str(rare), str(common))
    }


def label_variants(cells: pd.Series) -> tuple[int, int]:
    """(rows in another spelling of a label, labels written more than one way): see
    ``_variants``."""
    other, groups = _variants(cells)
    return int(other.sum()), groups


def _variants(cells: pd.Series) -> tuple[pd.Series, int]:
    """(each other spelling of a label with its rows, labels written more than one way): a label
    is the cells that share ``spelled``, and the rare ones one slip of the keys away from it; its
    most frequent form is the one it goes by."""
    forms = cells.dropna().astype(str).value_counts()
    forms = forms[forms.index.str.strip() != ""]
    if forms.empty:
        return forms, 0
    keys = forms.index.map(spelled)
    slips = _meant(forms.groupby(keys).sum())
    keys = keys.map(lambda key: slips.get(key, key))
    written = [sizes for _, sizes in forms.groupby(keys) if len(sizes) > 1]
    main = [sizes.idxmax() for sizes in written]
    return forms[[f for sizes in written for f in sizes.index if f not in main]], len(written)


def _end_code(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    try:
        value = float(finding.statistics["value"])
    except (KeyError, TypeError, ValueError):
        return None
    numbers = pd.to_numeric(frame[finding.columns[0]], errors="coerce")
    return numbers == value


def _missing_word(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    words = {str(w).strip().casefold() for w in finding.statistics.get("words") or []}
    if not words:
        return None
    if finding.reads_outcome:  # one such word written as another mends nothing
        words |= set(MISSING_WORDS)
    cells = frame[finding.columns[0]]
    if finding.statistics.get("basis") == READ:  # the very cells a step on them empties
        return cells.map(cell_key).isin(finding.statistics["words"])
    if finding.statistics.get("basis") == "declared":
        # the codes a file names, ranges and numbers among them, as the check reads them
        return declared_mask(cells, [str(w) for w in finding.statistics["words"]])
    return cells.astype("string").str.strip().str.casefold().isin(words)


def _mixed_types(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    """The cells of the rarer kind, numbers or words, a missing word being neither; in the
    outcome it is a word too, for it makes classes of the numbers as any other does."""
    if "kept_as" in finding.statistics or finding.source == "agent":
        return None  # not in the table to count, or said by the agent of something else it saw
    text = frame[finding.columns[0]].dropna().astype("string").str.strip()
    text = text[text != ""]
    if not finding.reads_outcome:
        text = text[~text.str.lower().isin(MISSING_WORDS)]
    numbers = numbers_of(text).notna()
    rarer = numbers if numbers.sum() * 2 <= len(text) else ~numbers
    return rarer.reindex(frame.index, fill_value=False)


def _exact_duplicates(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    if any(c not in frame.columns for c in finding.columns):
        return None  # with a compared column gone, rows that differed now collide
    return frame.duplicated(subset=finding.columns)


def _label_variant(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    if spellings := finding.statistics.get("spellings"):
        return as_written(frame[finding.columns[0]]).isin(list(spellings))
    cells = frame[finding.columns[0]]
    return cells.notna() & cells.astype(str).isin(_variants(cells)[0].index)


def _unit_scale(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    """The rows still past the bound between the two units."""
    if finding.statistics.get("bound") is None:
        return None  # recorded by the agent in its own words
    s, numbers = finding.statistics, pd.to_numeric(frame[finding.columns[0]], errors="coerce")
    above = s.get("side") == "above"
    return numbers > s["bound"] if above else (numbers > 0) & (numbers < s["bound"])


def _out_of_range(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    """The cells still outside the range it was recorded with."""
    if first := finding.statistics.get("first"):  # the ends of the other dates (``far_dates``)
        times = dates_of(frame[finding.columns[0]], finding.statistics.get("day_first"))
        first = pd.Timestamp(first).normalize()  # a step may have kept the days alone
        return (times < first) | (times > finding.statistics["last"])
    broken = breaks(frame, finding.columns[0], finding.statistics)
    return broken.any(axis=1) if broken.shape[1] else None


#: what can be said to hold for every value of a column (``breaks``)
RULES = ("low", "high", "written", "follows")


def breaks(frame: pd.DataFrame, column: str, rule: Mapping[str, Any]) -> pd.DataFrame:
    """The rows whose value is not what was said to hold for the column, by the part of the rule:
    a number below ``low`` or above ``high``; a text not ``written`` that way (a regular expression
    for the whole cell, read by RE2, whose time no expression can blow up); one other than most
    rows of its value of the column it ``follows`` hold. An empty cell breaks nothing."""
    cells, out = frame[column], pd.DataFrame(index=frame.index)
    if rule.get("low") is not None or rule.get("high") is not None:
        numbers = pd.to_numeric(cells, errors="coerce")
        if rule.get("low") is not None:
            out["low"] = numbers.lt(rule["low"]).fillna(False).astype(bool)
        if rule.get("high") is not None:
            out["high"] = numbers.gt(rule["high"]).fillna(False).astype(bool)
    # a code with gaps is read as a number: 10003.0 is how the table shows 10003
    shown = cells.map(cell_key) if pd.api.types.is_float_dtype(cells) else cells
    text = as_written(shown) if rule.get("written") or rule.get("follows") else cells
    if rule.get("written"):
        held = pc.match_substring_regex(
            pa.array(text, type=pa.string(), from_pandas=True), f"^(?:{rule['written']})$"
        )
        out["written"] = ~held.fill_null(True).to_numpy(zero_copy_only=False)
    if rule.get("follows"):
        rows = pd.DataFrame({"by": as_written(frame[rule["follows"]]), "is": text}).dropna()
        same = rows.groupby(["by", "is"])["is"].transform("size")
        most = same.groupby(rows["by"]).transform("max")
        agreed = most * 2 > rows.groupby("by")["is"].transform("size")
        out["follows"] = (agreed & (same < most)).reindex(frame.index, fill_value=False)
    return out


#: the kinds whose condition marks rows, by kind; None when the finding does not say what it
#: counted (it cannot be checked again)
COUNTS: dict[str, Callable[[pd.DataFrame, Finding], pd.Series | None]] = {
    "end_code": _end_code,
    "zero_at_end": _end_code,
    "missing_word": _missing_word,
    "mixed_types": _mixed_types,
    "exact_duplicates": _exact_duplicates,
    "label_variant": _label_variant,
    "unit_scale": _unit_scale,
    "out_of_range": _out_of_range,
}


#: how far, as a ratio, a converted value may lie from the exact power: rounding, no more
ROUNDED = 1.05


def unit_left(
    was: pd.Series, now: pd.Series, marked: pd.Index, power: float, side: str
) -> int | None:
    """How many rows of a column were not put right, row by row: those of ``marked`` whose value
    did not move by ``power`` against the others (by another factor, or to a value of its own, zero
    among them, is not right either), and the others that did, whichever way. A row dropped or a
    cell emptied is in no unit. ``was`` and ``now``: the column before and after, by one index.
    Whichever of the two units the column was put in, the rows end in the same one. None when the
    others did not move alike: there is then nothing to follow the marked ones against."""
    kept = now.dropna().index.intersection(was[was > 0].index)
    before, after = was[kept].astype("float64"), now[kept].astype("float64")
    moved = np.log10(after.where(after > 0) / before)
    of_marked = pd.Series(kept.isin(marked), index=kept)
    usual = moved[~of_marked].median()
    apart = (moved - usual) * (-1 if side == "above" else 1)
    near = np.log10(ROUNDED)
    if not (apart[~of_marked].abs() <= near).mean() > 0.5:
        return None
    # a price now zero or below it has no ratio: it did not move by the power
    left = ~((apart - np.log10(power)).abs() <= near)
    turned = (apart.abs() - np.log10(power)).abs() <= near
    return int(left.where(of_marked, turned).sum())


def marked(frame: pd.DataFrame, finding: Finding) -> pd.Series | None:
    """The rows of ``frame`` that meet ``finding``'s condition; None for a kind with no count, or a
    finding that does not say what it counted."""
    count = COUNTS.get(finding.kind)
    if count is None or not finding.columns:
        return None
    if finding.kind != "exact_duplicates" and finding.columns[0] not in frame.columns:
        return pd.Series(False, index=frame.index)
    found = count(frame, finding)
    return None if found is None else found.fillna(False).astype(bool)


def recheck(frame: pd.DataFrame, finding: Finding) -> int | None:
    """How many rows or cells of ``frame`` still meet ``finding``'s condition (``marked``): 0 means
    fixed. A bound between two units says nothing of a row once its column was changed:
    ``unit_left`` follows the rows."""
    found = marked(frame, finding)
    return None if found is None else int(found.sum())
