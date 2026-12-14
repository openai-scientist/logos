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

import pandas as pd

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


def label_variants(cells: pd.Series) -> tuple[int, int]:
    """(rows in another spelling of a label, labels written more than one way): a label is
    the cells that share ``spelled``; its most frequent form is the one it goes by."""
    forms = cells.dropna().astype(str).value_counts()
    forms = forms[forms.index.str.strip() != ""]
    if forms.empty:
        return 0, 0
    keys = forms.index.map(spelled)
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
    cells = frame[finding.columns[0]]
    if finding.statistics.get("basis") == "declared":
        # the codes the source declares, ranges and numbers among them, as the check reads them
        return int(declared_mask(cells, [str(w) for w in finding.statistics["words"]]).sum())
    return int(cells.astype("string").str.strip().str.casefold().isin(words).fillna(False).sum())


def _exact_duplicates(frame: pd.DataFrame, finding: Finding) -> int:
    if any(c not in frame.columns for c in finding.columns):
        return -1  # with a compared column gone, rows that differed now collide
    return int(frame.duplicated(subset=finding.columns).sum())


def _label_variant(frame: pd.DataFrame, finding: Finding) -> int:
    return label_variants(frame[finding.columns[0]])[0]


def _unit_scale(frame: pd.DataFrame, finding: Finding) -> int:
    """The rows still past the bound between the two units."""
    numbers = pd.to_numeric(frame[finding.columns[0]], errors="coerce")
    bound = float(finding.statistics["bound"])
    past = numbers > bound if finding.statistics.get("side") == "above" else numbers < bound
    return int(past.sum())


#: the kinds whose condition is a count, by kind; the count is -1 when the finding does not say
#: what it counted (it cannot be checked again)
COUNTS: dict[str, Callable[[pd.DataFrame, Finding], int]] = {
    "end_code": _end_code,
    "zero_at_end": _end_code,
    "missing_word": _missing_word,
    "exact_duplicates": _exact_duplicates,
    "label_variant": _label_variant,
    "unit_scale": _unit_scale,
}


def recheck(frame: pd.DataFrame, finding: Finding) -> int | None:
    """How many rows or cells of ``frame`` still meet ``finding``'s condition: 0 means fixed;
    None for a kind with no count, or a finding that does not say what it counted."""
    count = COUNTS.get(finding.kind)
    if count is None or not finding.columns:
        return None
    if finding.kind != "exact_duplicates" and finding.columns[0] not in frame.columns:
        return 0
    found = count(frame, finding)
    return None if found < 0 else found
