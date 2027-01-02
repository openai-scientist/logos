"""Which group of the researcher's question holds the rows nobody settled.

A doubt handed on as "24 dates lie in 2115" leaves the reader to ask whether it bears on their
comparison. Code answers with how many of its rows each group holds. What the rows do to the
outcome is not told here: who cleans could then choose by the answer. The answer without them is
given once the plan is locked (``logos_execution.doubts``)."""

from __future__ import annotations

from logos_data.objects import CleanVersion, Finding
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import context_of
from logos_dataset.recheck import COUNTS, marked

_UNKNOWN = "Which group holds these rows cannot be told: "


def compared(cleaning: Cleaning) -> str:
    """The column whose groups the researcher's question compares, as last understood."""
    understood = context_of(cleaning.record)
    column = understood.compares if understood else ""
    return column if column in cleaning.frame.columns else ""


def held_by(cleaning: Cleaning, version: CleanVersion, finding: Finding) -> tuple[str, int]:
    """How many of the rows of ``finding`` left in ``version`` each group holds, in words, and how
    many they are; no words where the question compares no groups or the finding marks no rows."""
    by, y = compared(cleaning), cleaning.outcome
    if not by or y is None or by == y or finding.kind not in COUNTS:
        return "", 0
    if finding.reads_outcome or y in finding.columns:
        return (f"They are values of {y} itself: which group holds them, and the answer without "
                "them, can be told only once the plan is locked."), 0  # fmt: skip
    table = cleaning.exploration(cleaning.tier2(version))
    if by not in table.columns:
        return f"{_UNKNOWN}{by} is not in the clean table.", 0
    rows, fewest = marked(table, finding), cleaning.p.min_cell
    if rows is None:
        return f"{_UNKNOWN}nothing tells which rows are wrong.", 0
    n, sizes = int(rows.sum()), table[by].value_counts()
    if not n:
        return "None of these rows is among those open for exploration.", 0
    if n < fewest:
        return f"{_UNKNOWN}fewer than {fewest} rows, too few to show a number of.", n
    if not 2 <= len(sizes) <= cleaning.p.max_levels:
        return f"{_UNKNOWN}{by} holds {len(sizes)} values, not groups to compare.", n
    held = table[by][rows].value_counts()
    said = [
        f"{f'fewer than {fewest}' if 0 < (k := int(held.get(name, 0))) < fewest else f'{k:,}'}"
        f" of the {size:,} rows of {name}"
        for name, size in sizes.items()
    ]
    nowhere = int((table[by].isna() & rows).sum())
    said += [f"{nowhere:,} of the rows with no {by}"] if nowhere >= fewest else []
    return f"These rows are {', '.join(said)}.", n
