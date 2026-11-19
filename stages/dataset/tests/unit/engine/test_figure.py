"""The participant-flow figure of the data card: plain SVG drawn from the counts of the run."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from logos_dataset import figure, record

SVG = "{http://www.w3.org/2000/svg}"


def _texts(svg: str) -> list[str]:
    root = ET.fromstring(svg)
    return ["".join(t.itertext()) for t in root.iter(f"{SVG}text")]


def _steps(read=100, complete=80):
    return [
        record.FlowStep("read", "Rows in the file", read),
        record.FlowStep("cleaned", "Rows after cleaning", read),
        record.FlowStep(
            "complete", "Rows with an answer on every column of the question", complete
        ),
    ]


def _rects(svg: str) -> list[tuple[float, float, float, float]]:
    """Every box as (x, y, width, height), in the order the figure draws them."""
    root = ET.fromstring(svg)
    return [
        (float(r.get("x")), float(r.get("y")), float(r.get("width")), float(r.get("height")))
        for r in root.iter(f"{SVG}rect")
    ]


def test_a_long_label_widens_its_box_instead_of_running_into_the_box_beside_it():
    # The figure carries no font, so a box sized for a narrow one overlaps its neighbour in the
    # reader's. Every box has to be wide enough for the text drawn inside it.
    svg = figure.flow_svg(_steps(), [("JobSat", 20)], 5, "Survey")
    root = ET.fromstring(svg)
    boxes = _rects(svg)
    for text in root.iter(f"{SVG}text"):
        x, line = float(text.get("x")), "".join(text.itertext())
        if text.get("font-weight"):  # the figure's own title sits above the boxes
            continue
        holder = next((b for b in boxes if b[0] <= x <= b[0] + b[2]), None)
        assert holder is not None, line
        assert x + len(line) * 7 <= holder[0] + holder[2], line


def test_the_figure_is_wide_enough_for_every_box_it_draws():
    svg = figure.flow_svg(_steps(), [("JobSat", 20)], 5, "Survey")
    width = float(ET.fromstring(svg).get("viewBox").split()[2])
    for x, _y, box_w, _h in _rects(svg):
        assert x + box_w <= width
