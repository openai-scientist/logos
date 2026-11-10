"""The participant-flow figure of the data card, as plain SVG: the rows from the file to the parts
the analysis uses, and the empty cells of each column of the question. It is drawn from counts
only, and a count between 1 and ``min_cell - 1``, or one that gives such a count back by
subtraction, is withheld."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from logos_tables.quality import names_small, suppress_counts

from logos_dataset.record import FlowStep

_WIDTH, _BOX_W, _BOX_H, _GAP = 680, 300, 44, 28
_SIDE_X = 360
_MISSING_SHOWN = 6


def _shown(n: int | None) -> str:
    return "withheld" if n is None else str(n)


def _box(x: int, y: int, width: int, height: int, lines: Sequence[str]) -> str:
    rect = (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="4" '
        'fill="none" stroke="currentColor"/>'
    )
    texts = "".join(
        f'<text x="{x + 10}" y="{y + 18 + 16 * i}" font-size="13">{escape(line)}</text>'
        for i, line in enumerate(lines)
    )
    return rect + texts


def flow_svg(
    steps: Sequence[FlowStep],
    missing: Sequence[tuple[str, int | None]],
    min_cell: int,
    title: str,
) -> str:
    """The flow as one SVG document; ``missing`` holds the empty cells of each question column."""
    boxes, arrows = [], []
    y = 40
    by_name = {s.name: s.rows for s in steps}
    for i, step in enumerate(steps):
        rows = step.rows
        read = by_name.get("read")
        if step.name == "complete" and rows is not None and read is not None:
            rows = None if names_small(rows, read, min_cell) else rows  # it would name the rest
        boxes.append(_box(20, y, _BOX_W, _BOX_H, [f"{step.label}: {_shown(rows)}"]))
        if step.name == "complete":
            complete = step.rows
            left = None if read is None or complete is None else read - complete
            left = suppress_counts({"n": left}, min_cell)["n"] if left is not None else None
            side = [f"Not complete: {_shown(left)}"]
            side += [
                f"{name}: {_shown(suppress_counts({'n': n}, min_cell)['n'])}"
                for name, n in missing[:_MISSING_SHOWN]
            ]
            if len(missing) > _MISSING_SHOWN:
                side.append(f"and {len(missing) - _MISSING_SHOWN} more columns")
            boxes.append(_box(_SIDE_X, y, _WIDTH - _SIDE_X - 20, 20 + 16 * len(side), side))
            arrows.append(
                f'<line x1="{20 + _BOX_W}" y1="{y + _BOX_H // 2}" x2="{_SIDE_X}" '
                f'y2="{y + _BOX_H // 2}" stroke="currentColor" marker-end="url(#a)"/>'
            )
        if i + 1 < len(steps):
            x = 20 + _BOX_W // 2
            arrows.append(
                f'<line x1="{x}" y1="{y + _BOX_H}" x2="{x}" y2="{y + _BOX_H + _GAP}" '
                'stroke="currentColor" marker-end="url(#a)"/>'
            )
        y += _BOX_H + _GAP
    height = y + 10
    label = f"Participant flow of {title}"
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {height}" '
        f'width="{_WIDTH}" height="{height}" role="img" aria-label="{escape(label, quote=True)}" '
        'font-family="sans-serif">'
        '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" '
        'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="currentColor"/></marker></defs>'
        f"<title>{escape(label)}</title>"
        f'<text x="20" y="22" font-size="15" font-weight="bold">{escape(label)}</text>'
    )
    return head + "".join(arrows) + "".join(boxes) + "</svg>\n"
