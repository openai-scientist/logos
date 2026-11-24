"""A model reads the Table 1 rows of the columns the analyses use and the group counts, not a
histogram bin or a column no analysis names; the ledger itself keeps every row."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.steps.common import table_one_shown


def _evidence(inputs: list[tuple[list[str], bool]], outcome: list[str]):
    spec = SimpleNamespace(
        inputs=[SimpleNamespace(column_names=c, used=u) for c, u in inputs],
        outcome=SimpleNamespace(source_columns=outcome),
    )
    return SimpleNamespace(pkg=SimpleNamespace(protocol=SimpleNamespace(specification=spec)))


def test_only_the_analysed_columns_and_the_counts_are_read():
    shown = table_one_shown(_evidence([(["Units"], True), (["Age", "Gender"], True)], ["Target"]))
    assert shown("H1-main")  # not Table 1
    assert shown("H1-main-table-one-low-n") and shown("H1-main-table-one-low-n.n")
    assert shown("H1-main-table-one-low-Age-mean") and shown("H1-main-table-one-low-Age-mean.n")
    assert shown("H1-main-table-one-high-Target-share of Dropout")
    assert not shown("H1-main-table-one-low-Age-bin-3")
    assert not shown("H1-main-table-one-low-Marital status-mean")


def test_a_package_that_names_no_column_shows_every_column_but_no_bin():
    shown = table_one_shown(_evidence([([], True)], []))
    assert shown("H1-main-table-one-low-Marital status-mean")
    assert not shown("H1-main-table-one-low-Age-bin-0")
