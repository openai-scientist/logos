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
