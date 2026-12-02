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


def test_a_cells_count_of_records_said_by_its_group_is_read_once():
    from logos_writing.steps.common import _restates_group_count

    ledger = {
        "H1-main-table-one-low-n": SimpleNamespace(value=845),
        "H1-main-table-one-low-Age-mean": SimpleNamespace(value=21.3),
    }
    # The mean is taken over the whole group: its count is the group's, said by the group.
    assert _restates_group_count(
        "H1-main-table-one-low-Age-mean.n", SimpleNamespace(value=845), ledger
    )
    # A cell taken over fewer records (missing values) says its own count.
    assert not _restates_group_count(
        "H1-main-table-one-low-Age-mean.n", SimpleNamespace(value=830), ledger
    )
    # The group's own count, a cell with no group count, and a line outside Table 1 are kept.
    assert not _restates_group_count(
        "H1-main-table-one-low-n.n", SimpleNamespace(value=845), ledger
    )
    assert not _restates_group_count(
        "H1-main-table-one-mid-Age-mean.n", SimpleNamespace(value=845), ledger
    )
    assert not _restates_group_count("H1-main.n", SimpleNamespace(value=845), ledger)


def test_a_reader_that_prints_no_number_reads_no_cell_of_table_one_but_the_group_counts():
    import json

    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.evidence import build_evidence
    from logos_writing.steps.common import ledger_lines, reading_lines

    from .support.data import erp_bytes

    base = ExperimentResultPackage.model_validate(json.loads(erp_bytes()))
    one = base.results.descriptives[0]
    cells = [
        one.model_copy(update={"descriptive_id": f"H1-main-table-one-{g}-{c}"})
        for g in ("low", "high")
        for c in ("n", "Age at enrollment-median")
    ]
    pkg = base.model_copy(
        update={
            "results": base.results.model_copy(
                update={"descriptives": [*base.results.descriptives, *cells]}
            )
        }
    )
    evidence = build_evidence(pkg)
    keys = [x.split(" = ", 1)[0] for x in reading_lines(evidence)]
    assert "H1-main-table-one-low-n" in keys and "H1-main-table-one-high-n" in keys
    assert not any("Age at enrollment-median" in k for k in keys)
    # Every other line is the writer's own: the reader loses nothing outside Table 1.
    outside = [x for x in ledger_lines(evidence) if "-table-one-" not in x.split(" = ", 1)[0]]
    assert all(x in reading_lines(evidence) for x in outside)
