"""A finding's own condition, counted again on a table.

The suite says nothing when a column no longer fits a check: after a recode, ``end_codes`` and
``missing_words`` return no finding at all on the column, neither a clear nor a skip. Silence is
then no proof that a step fixed the finding. For the kinds whose condition is a count of rows or
cells, the count itself is taken again on the clean table: the finding is fixed when it is zero.

``recheck(frame, finding)`` gives that count, or None for a kind with no count of its own; a
finding on a column the table no longer holds counts zero (the column was dropped)."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable

import numpy as np
import pandas as pd

from logos_data.harmonise import numbers_of
from logos_data.masks import MISSING_WORDS
from logos_data.objects import Finding
from logos_dataset.profile import declared_mask

#: Marks a typist leaves at the end or the start of a label. A sign that carries meaning there
#: ("A+", "<5", "-1", ".5") is none of them.
_AFTER, _BEFORE = " .,;:_", " ,;:_"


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
    """(rows in another spelling of a label, labels written more than one way): a label is
    the cells that share ``spelled``, and the rare ones one slip of the keys away from it; its
    most frequent form is the one it goes by."""
    forms = cells.dropna().astype(str).value_counts()
    forms = forms[forms.index.str.strip() != ""]
    if forms.empty:
        return 0, 0
    keys = forms.index.map(spelled)
    slips = _meant(forms.groupby(keys).sum())
    keys = keys.map(lambda key: slips.get(key, key))
    rows = groups = 0
    for _key, sizes in forms.groupby(keys):
        if len(sizes) > 1:
            groups += 1
            rows += int(sizes.sum() - sizes.max())
    return rows, groups


def _end_code(frame: pd.DataFrame, finding: Finding) -> int:
    try:
        value = float(finding.statistics["value"])
    except (KeyError, TypeError, ValueError):
        return -1
    numbers = pd.to_numeric(frame[finding.columns[0]], errors="coerce")
    return int((numbers == value).sum())


def _missing_word(frame: pd.DataFrame, finding: Finding) -> int:
    words = {str(w).strip().casefold() for w in finding.statistics.get("words") or []}
    if not words:
        return -1
    if finding.reads_outcome:  # one such word written as another mends nothing
        words |= set(MISSING_WORDS)
    cells = frame[finding.columns[0]]
    if finding.statistics.get("basis") == "declared":
        # the codes the source declares, ranges and numbers among them, as the check reads them
        return int(declared_mask(cells, [str(w) for w in finding.statistics["words"]]).sum())
    return int(cells.astype("string").str.strip().str.casefold().isin(words).fillna(False).sum())


def _mixed_types(frame: pd.DataFrame, finding: Finding) -> int:
    """The cells of the rarer kind, numbers or words, a missing word being neither; in the
    outcome it is a word too, for it makes classes of the numbers as any other does."""
    if "kept_as" in finding.statistics or finding.source == "agent":
        return -1  # not in the table to count, or said by the agent of something else it saw
    text = frame[finding.columns[0]].dropna().astype("string").str.strip()
    text = text[text != ""]
    if not finding.reads_outcome:
        text = text[~text.str.lower().isin(MISSING_WORDS)]
    numbers = int(numbers_of(text).notna().sum())
    return min(numbers, len(text) - numbers)


def _exact_duplicates(frame: pd.DataFrame, finding: Finding) -> int:
    if any(c not in frame.columns for c in finding.columns):
        return -1  # with a compared column gone, rows that differed now collide
    return int(frame.duplicated(subset=finding.columns).sum())


def _label_variant(frame: pd.DataFrame, finding: Finding) -> int:
    return label_variants(frame[finding.columns[0]])[0]


def _unit_scale(frame: pd.DataFrame, finding: Finding) -> int:
    """The rows still past the bound between the two units."""
    if finding.statistics.get("bound") is None:
        return -1  # recorded by the agent in its own words
    s, numbers = finding.statistics, pd.to_numeric(frame[finding.columns[0]], errors="coerce")
    above = s.get("side") == "above"
    past = numbers > s["bound"] if above else (numbers > 0) & (numbers < s["bound"])
    return int(past.sum())


def _out_of_range(frame: pd.DataFrame, finding: Finding) -> int:
    """The cells still outside the range it was recorded with."""
    low, high = finding.statistics.get("low"), finding.statistics.get("high")
    if low is None and high is None:
        return -1
    numbers = pd.to_numeric(frame[finding.columns[0]], errors="coerce")
    outside = numbers < low if low is not None else numbers > high
    return int((outside | (numbers > high) if high is not None else outside).sum())


#: the kinds whose condition is a count, by kind; the count is -1 when the finding does not say
#: what it counted (it cannot be checked again)
COUNTS: dict[str, Callable[[pd.DataFrame, Finding], int]] = {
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


def recheck(frame: pd.DataFrame, finding: Finding) -> int | None:
    """How many rows or cells of ``frame`` still meet ``finding``'s condition: 0 means fixed;
    None for a kind with no count, or a finding that does not say what it counted. A bound between
    two units says nothing of a row once its column was changed: ``unit_left`` follows the rows."""
    count = COUNTS.get(finding.kind)
    if count is None or not finding.columns:
        return None
    if finding.kind != "exact_duplicates" and finding.columns[0] not in frame.columns:
        return 0
    found = count(frame, finding)
    return None if found < 0 else found
