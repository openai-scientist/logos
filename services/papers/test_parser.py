"""Provenance conversion and optional real Docling parsing smoke."""

import os
from pathlib import Path

import pytest

from parser import _to_top_left_bbox, parse_paper


def test_pdf_points_convert_bottom_left_without_guessing_page_height():
    assert _to_top_left_bbox(
        1, {"l": 10, "t": 700, "r": 50, "b": 680, "coord_origin": "BOTTOMLEFT"}, {1: 792}
    ) == [1, 10, 92, 50, 112]
    with pytest.raises(KeyError):
        _to_top_left_bbox(
            1, {"l": 10, "t": 700, "r": 50, "b": 680, "coord_origin": "BOTTOMLEFT"}, {}
        )


@pytest.mark.skipif(os.getenv("PAPERS_PARSE_TESTS") != "1", reason="downloads Docling models")
def test_tiny_pdf_has_page_and_bounding_boxes():
    path = Path(__file__).parent / "fixtures" / "tiny.pdf"
    nodes, stats = parse_paper(path, project_id="project", file_id="file")
    assert nodes and stats["chunks_with_provenance"] == len(nodes)
    assert nodes[0].metadata["page"] == 1
    assert nodes[0].metadata["page_width"] > 0
    assert nodes[0].metadata["page_height"] > 0
    assert nodes[0].metadata["bboxes"]


def test_reference_tables_have_row_locators_and_limits(tmp_path):
    from parser import parse_table

    path = tmp_path / "codebook.csv"
    path.write_text("name,description\nage,Age in years\n", encoding="utf-8")
    nodes, _ = parse_table(path, project_id="project", file_id="file")
    assert nodes[1].text == "age | Age in years"
    assert nodes[1].metadata["locator"] == {"type": "row", "row": 2}
    assert nodes[1].metadata["page"] is None
    assert nodes[1].node_id == "project:file:1"
    path.write_text(",".join(str(i) for i in range(101)), encoding="utf-8")
    with pytest.raises(ValueError, match="100 columns"):
        parse_table(path, project_id="project", file_id="file")


def test_tsv_and_excel_reference_locators(tmp_path):
    from openpyxl import Workbook

    from parser import parse_table

    path = tmp_path / "reference.tsv"
    path.write_text("variable\tlabel\nscore\tTotal score\n", encoding="utf-8")
    nodes, _ = parse_table(path, project_id="p", file_id="f")
    assert nodes[1].text == "score | Total score"
    book = Workbook()
    book.active.title = "Dictionary"
    book.active.append(["score", "Total score"])
    path = tmp_path / "reference.xlsx"
    book.save(path)
    nodes, _ = parse_table(path, project_id="p", file_id="f")
    assert nodes[0].metadata["locator"] == {"type": "row", "row": 1, "sheet": "Dictionary"}


def test_excel_reference_without_declared_dimensions(tmp_path):
    from openpyxl import Workbook

    from parser import parse_table

    book = Workbook(write_only=True)
    book.create_sheet("Codebook").append(["age", "Years"])
    path = tmp_path / "streamed.xlsx"
    book.save(path)
    nodes, _ = parse_table(path, project_id="p", file_id="f")
    assert nodes[0].text == "age | Years"
