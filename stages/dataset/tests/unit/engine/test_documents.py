"""The documentation of a dataset, and the rule that a codebook mark stands on a real passage."""

import json

import pytest

from logos_dataset import documents
from logos_dataset.workspace import put, row_of
from tests.support import one_row, prepared

TEXT = "Salary: yearly pay in USD, valid from 1,000 to 1,000,000.\nJobSat satisfaction: Low, High."


def _with_text(ws, text=TEXT):
    records, _ = documents.stored([documents.Member("guide.txt", "document", text.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    _with_text(ws)
    return ctx, ws


_ROWS = 40


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "pipes.txt",
            "\n".join(f"{i}|Male|Toronto|{30000 + i}|Yes" for i in range(_ROWS)),
        ),
        (
            "fixed.txt",
            "\n".join(f"{i:<8}{20 + i % 40:<8}{30000 + i:<10}" for i in range(_ROWS)),
        ),
        ("fixed.dat", "\n".join(f"{i:<8}Male    {30000 + i:<10}" for i in range(_ROWS))),
        (
            "quoted.txt",
            "\n".join(
                f'{i},Male,"Toronto, ON",{30000 + i}' if i % 3 == 0 else f"{i},Female,Boston,{i}"
                for i in range(_ROWS)
            ),
        ),
        (
            "lines.jsonl",
            "\n".join(f'{{"id": {i}, "city": "Toronto, ON"}}' for i in range(_ROWS)),
        ),
        ("rows.txt", "\n".join(f'{{"id": {i}, "sex": "Male"}}' for i in range(_ROWS))),
        ("array.json", json.dumps([{"id": i, "sex": "Male"} for i in range(_ROWS)])),
        ("array.txt", json.dumps([{"id": i, "sex": "Male"} for i in range(_ROWS)])),
        (
            "small.md",
            "| 1 | Male | 41 |\n| 2 | Female | 37 |\n| 3 | Male | 29 |\n| 4 | Male | 33 |",
        ),
        ("one_column.txt", "\n".join(["Male", "Female"] * 20)),
        ("wide.xlsm", "not read at all"),
    ],
)
def test_a_table_of_data_rows_never_becomes_a_document(name, body):
    records, gaps = documents.stored([documents.Member(name, "document", body.encode())], 99999)
    assert records == []
    assert len(gaps) == 1 and "may hold data rows" in gaps[0] and name in gaps[0]


def test_a_quote_not_in_the_documentation_is_refused_and_a_copied_one_is_kept(state):
    ctx, ws = state
    invented = "Salary is valid from 1,000 to 1,000,000 in every wave."
    refused = one_row(
        ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=invented
    )
    assert "not in the documentation" in refused["error"]
    assert "rule_evidence" not in row_of(ws, "Pay")

    # Spacing and case differ, as when a PDF breaks a line: the passage is still found.
    copied = "yearly pay in usd,   valid from 1,000\nto 1,000,000"
    assert one_row(
        ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=copied
    )["ok"]
    assert row_of(ws, "Pay")["source_mark"] == "codebook"
    assert row_of(ws, "Pay")["rule_evidence"] == {"quote": copied, "locator": "guide.txt"}


def test_a_codebook_quote_cannot_launder_a_bound_the_model_set_before(state):
    ctx, ws = state
    assert one_row(ctx, ws, column="Pay", min=7, rule_source="model")["ok"]
    result = one_row(
        ctx,
        ws,
        column="Pay",
        max=1_000_000,
        rule_source="codebook",
        quote="valid from 1,000 to 1,000,000",
    )
    assert "does not state 7" in result["error"]
    assert row_of(ws, "Pay")["source_mark"] == "model"
