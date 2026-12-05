"""The figures of a stage's story as complete Vega-Lite v5 specifications, and their rendering to
SVG and PNG. The specification holds every number, label, unit, reference line, colour and shape
meaning, order and caption a reader sees, with an ``item_id`` on each mark, so a page draws it and
computes nothing. The numbers are the rows the stage computed; only positions on the page are
worked out here. A figure whose rows cannot be drawn raises ``NotDrawn`` with the reason."""

from __future__ import annotations

import math
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from management.research.package.common import is_number

FORMATS = ("svg", "png")
SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"
_VL_VERSION = "5.21"
_INK, _MUTE, _GRID, _MARK, _FILL = "#1b1f24", "#505a66", "#d7dce2", "#0b5cad", "#e8f1fb"
_MOST_ROWS = 60
_WIDTH = 520
#: The colour of a mark says which rows its numbers come from.
ROWS_MEANING = {
    "exploration": ("Exploration rows", "#8a5a00"),
    "confirmation": ("Confirmation rows", _MARK),
    "": ("Not tied to a part of the rows", _INK),
}
#: The shape of a mark says what kind of run its number is.
ROLE_MEANING = {
    "locked": ("Planned in the locked protocol", "diamond"),
    "fork": ("Another specification (fork)", "circle"),
    "post hoc": ("Run after the results were opened", "triangle-up"),
    "negative control": ("Negative control", "square"),
    "sensitivity": ("Sensitivity check", "cross"),
    "": ("Estimate", "circle"),
}
_CONFIG = {
    "font": "sans-serif",
    "view": {"stroke": None},
    "axis": {
        "labelColor": _MUTE,
        "titleColor": _INK,
        "domainColor": _MUTE,
        "gridColor": _GRID,
        "labelFontSize": 11,
        "titleFontSize": 11,
    },
    "title": {"anchor": "start", "color": _INK, "fontSize": 12},
    "legend": {"orient": "bottom", "labelColor": _INK, "titleColor": _INK, "labelLimit": 320},
}
_WRAPPED = "split(datum.label, '\\n')"


class NotDrawn(ValueError):
    """Why a figure has no drawing."""


def said(value: Any) -> str:
    """A value as a reader reads it."""
    if value is None:
        return "withheld"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list | tuple):
        return ", ".join(said(v) for v in value)
    if isinstance(value, Mapping):
        return "; ".join(f"{k}: {said(v)}" for k, v in value.items())
    return str(value)


def _lines(value: Any, width: int = 36, most: int = 4) -> list[str]:
    found = textwrap.wrap(said(value), width) or [""]
    if len(found) > most:
        found = [*found[: most - 1], found[most - 1] + " …"]
    return found


def _wrapped(value: Any, width: int = 36, most: int = 4) -> str:
    return "\n".join(_lines(value, width, most))


@dataclass(frozen=True)
class _Figure:
    rows: Sequence[Mapping[str, Any]]
    unit: str
    rows_label: str
    references: Sequence[Mapping[str, Any]]
    item: str

    def item_id(self, index: int, part: str = "") -> str:
        return f"{self.item}/{index}" + (f"/{part}" if part else "")

    def numbered(self, *keys: str) -> list[tuple[int, Mapping[str, Any]]]:
        found = [(i, r) for i, r in enumerate(self.rows) if all(is_number(r.get(k)) for k in keys)]
        if not found:
            raise NotDrawn("no row holds a number to draw")
        return found

    def labelled(self, found: list[tuple[int, Mapping[str, Any]]], width: int) -> list[str]:
        """A label for each row, unique so two rows of one name stay two marks."""
        labels: list[str] = []
        for _, row in found:
            label = _wrapped(row.get("label"), width, 3)
            again = sum(x == label or x.startswith(f"{label} (") for x in labels)
            labels.append(f"{label} ({again + 1})" if again else label)
        return labels

    def colour(self) -> dict[str, Any]:
        name, colour = ROWS_MEANING[self.rows_label]
        return {
            "field": "rows_meaning",
            "type": "nominal",
            "title": "Colour",
            "scale": {"domain": [name], "range": [colour]},
        }

    def mark(self, index: int, **values: Any) -> dict[str, Any]:
        return {
            "item_id": self.item_id(index),
            "rows_meaning": ROWS_MEANING[self.rows_label][0],
            **values,
        }


def _values(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"values": list(rows)}


def _category(field: str, **axis: Any) -> dict[str, Any]:
    """An axis of names in the order of the data."""
    return {
        "field": field,
        "type": "nominal",
        "sort": None,
        "axis": {"title": None, "labelExpr": _WRAPPED, "labelLimit": 340, **axis},
    }


def _number(field: str, title: str | None, **more: Any) -> dict[str, Any]:
    return {"field": field, "type": "quantitative", "axis": {"title": title}, **more}


def _referenced(figure: _Figure) -> list[dict[str, Any]]:
    """The lines and bands the stage states the marks are read against, each with its label and
    where it comes from."""
    layers: list[dict[str, Any]] = []
    for i, ref in enumerate(figure.references):
        axis = ref.get("axis")
        if axis not in ("x", "y") or not is_number(ref.get("value")):
            continue
        row = {
            "at": ref["value"],
            "to": ref.get("to"),
            "note": f"{ref.get('label')}: {said(ref['value'])}",
            "source": ref.get("source"),
            "item_id": figure.item_id(i, "reference"),
        }
        place = {axis: {"field": "at", "type": "quantitative"}}
        if is_number(ref.get("to")):
            place[f"{axis}2"] = {"field": "to"}
            mark = {"type": "rect", "color": _GRID, "opacity": 0.5}
        else:
            mark = {"type": "rule", "color": _INK, "strokeDash": [4, 3]}
        layers.append({"data": _values([row]), "mark": mark, "encoding": place})
        note = {"type": "text", "color": _MUTE, "fontSize": 9, "align": "left"}
        # a note of a line across the x axis sits above the plot, clear of the marks
        offset = {"dx": 3, "dy": -4} if axis == "y" else {"dx": 3, "dy": -3 - 11 * (i % 3)}
        text_place = {
            axis: {"field": "at", "type": "quantitative"},
            **({"x": {"value": 2}} if axis == "y" else {"y": {"value": 0}}),
        }
        layers.append(
            {
                "data": _values([row]),
                "mark": {**note, **offset},
                "encoding": {**text_place, "text": {"field": "note"}},
            }
        )
    return layers


def _bar(figure: _Figure) -> dict[str, Any]:
    found = figure.numbered("value")
    labels = figure.labelled(found, 30)
    data = [
        figure.mark(i, label=label, value=row["value"], text=said(row["value"]))
        for (i, row), label in zip(found, labels, strict=True)
    ]
    x = _number("value", figure.unit or "value")
    return {
        "width": _WIDTH,
        "height": {"step": 28},
        "data": _values(data),
        "encoding": {"y": _category("label")},
        "layer": [
            {"mark": {"type": "bar"}, "encoding": {"x": x, "color": figure.colour()}},
            {
                "mark": {"type": "text", "align": "left", "dx": 3, "color": _INK},
                "encoding": {"x": x, "text": {"field": "text"}},
            },
        ],
    }


def _distribution(figure: _Figure) -> dict[str, Any]:
    key = "count" if any("count" in r for r in figure.rows) else "value"
    found = figure.numbered(key)
    labels = figure.labelled(found, 10)
    data = [
        figure.mark(i, label=label, value=row[key])
        for (i, row), label in zip(found, labels, strict=True)
    ]
    return {
        "width": _WIDTH,
        "height": 220,
        "data": _values(data),
        "mark": {"type": "bar"},
        "encoding": {
            "x": _category("label", labelAngle=-45),
            "y": _number("value", figure.unit or "rows"),
            "color": figure.colour(),
        },
    }


def _interval(figure: _Figure) -> dict[str, Any]:
    found = figure.numbered("value")
    labels = figure.labelled(found, 32)
    data, roles = [], []
    for (i, row), label in zip(found, labels, strict=True):
        role = row.get("role") or ("locked" if row.get("planned") else "")
        role = role if role in ROLE_MEANING else ""
        roles.append(role)
        low, high = row.get("low"), row.get("high")
        held = is_number(low) and is_number(high)
        words = said(row["value"]) + (f"  [{said(low)}, {said(high)}]" if held else "")
        data.append(
            figure.mark(
                i,
                label=label,
                value=row["value"],
                low=low if held else None,
                high=high if held else None,
                text=words,
                role_meaning=ROLE_MEANING[role][0],
            )
        )
    shown = list(dict.fromkeys(roles))
    x = _number("value", figure.unit or "estimate", scale={"zero": False})
    y = _category("label")
    return {
        "width": _WIDTH,
        "height": {"step": 38},
        "data": _values(data),
        "layer": [
            *_referenced(figure),
            {
                "transform": [{"filter": "isValid(datum.low)"}],
                "mark": {"type": "rule", "strokeWidth": 2},
                "encoding": {
                    "y": y,
                    "x": {**x, "field": "low"},
                    "x2": {"field": "high"},
                    "color": figure.colour(),
                },
            },
            {
                "mark": {"type": "point", "filled": True, "size": 80, "opacity": 1},
                "encoding": {
                    "y": y,
                    "x": x,
                    "color": figure.colour(),
                    "shape": {
                        "field": "role_meaning",
                        "type": "nominal",
                        "title": "Shape",
                        "scale": {
                            "domain": [ROLE_MEANING[r][0] for r in shown],
                            "range": [ROLE_MEANING[r][1] for r in shown],
                        },
                    },
                },
            },
            {
                "mark": {"type": "text", "dy": -11, "color": _INK, "fontSize": 9},
                "encoding": {"y": y, "x": x, "text": {"field": "text"}},
            },
        ],
    }


def _points(figure: _Figure, joined: bool) -> dict[str, Any]:
    found = figure.numbered("x", "y")
    data = [figure.mark(i, x=r["x"], y=r["y"], text=said(float(r["y"]))) for i, r in found]
    x = _number("x", figure.unit or "x", scale={"zero": False})
    y = _number("y", "power" if joined else "y")
    if joined:
        y["scale"] = {"domain": [0, max(1.08, max(r["y"] for _, r in found) * 1.1)]}
    marks: list[dict[str, Any]] = [{"type": "point", "filled": True, "size": 60, "opacity": 1}]
    if joined:
        marks.insert(0, {"type": "line"})
    layers = [{"mark": m, "encoding": {"x": x, "y": y, "color": figure.colour()}} for m in marks]
    if joined:
        layers.append(
            {
                "mark": {"type": "text", "dy": -10, "color": _INK, "fontSize": 9},
                "encoding": {"x": x, "y": y, "text": {"field": "text"}},
            }
        )
    return {
        "width": _WIDTH,
        "height": 240,
        "data": _values(data),
        "layer": [*_referenced(figure), *layers],
    }


def _heatmap(figure: _Figure) -> dict[str, Any]:
    rows = figure.rows
    ys = list(dict.fromkeys(said(r.get("row")) for r in rows))
    xs = list(dict.fromkeys(said(r.get("column")) for r in rows))
    if not rows or len(ys) * len(xs) > 400:
        raise NotDrawn("the grid has no cell or too many cells to draw")
    data = [
        figure.mark(
            i,
            row=_wrapped(r.get("row"), 26, 3),
            label=_wrapped(r.get("column"), 14, 3),
            value=r.get("value"),
            text=_wrapped(r.get("value"), 14, 3),
        )
        for i, r in enumerate(rows)
    ]
    numeric = all(is_number(r.get("value")) for r in rows)
    if numeric:
        colour: dict[str, Any] = {
            "field": "value",
            "type": "quantitative",
            "title": figure.unit or "value",
            "scale": {"scheme": "blues", "domainMin": 0},
        }
    else:
        words = list(dict.fromkeys(d["text"] for d in data))
        shades = ["#e8f1fb", "#c3d9f1", "#9bbfe6", "#f6e3bd", "#eac37a", "#d7dce2", "#b8c0ca"]
        colour = {
            "field": "text",
            "type": "nominal",
            "title": figure.unit or "value",
            "scale": {
                "domain": words,
                "range": [shades[i % len(shades)] for i in range(len(words))],
            },
        }
    place = {
        "x": _category("label", labelAngle=0, orient="top"),
        "y": _category("row"),
    }
    return {
        "width": {"step": 96},
        "height": {"step": 44},
        "data": _values(data),
        "encoding": place,
        "layer": [
            {"mark": {"type": "rect", "opacity": 0.85}, "encoding": {"color": colour}},
            {
                "mark": {"type": "text", "fontSize": 9, "lineBreak": "\n"},
                "encoding": {"text": {"field": "text"}, "color": {"value": _INK}},
            },
        ],
    }


def _canvas(width: int, height: int, x: tuple[float, float], y: tuple[float, float]) -> Any:
    """The scales of a drawing placed by position: no axis, ``y`` growing downwards."""
    return (
        {"field": "x", "type": "quantitative", "scale": {"domain": list(x)}, "axis": None},
        {
            "field": "y",
            "type": "quantitative",
            "scale": {"domain": list(y), "reverse": True},
            "axis": None,
        },
        {"width": width, "height": height},
    )


def _drawn(
    boxes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    x: dict[str, Any],
    y: dict[str, Any],
    size: dict[str, int],
) -> dict[str, Any]:
    """Boxes with their words, joined by lines with an arrow head at the end."""
    heads = [
        {
            "x": e["x"] + 0.8 * (e["x2"] - e["x"]),
            "y": e["y"] + 0.8 * (e["y2"] - e["y"]),
            "angle": e["angle"],
            "item_id": e["item_id"],
        }
        for e in edges
        if e.get("head", True)
    ]
    layers: list[dict[str, Any]] = []
    if edges:
        layers += [
            {
                "data": _values(edges),
                "mark": {"type": "rule", "color": _MUTE},
                "encoding": {"x": x, "y": y, "x2": {"field": "x2"}, "y2": {"field": "y2"}},
            },
            {
                "data": _values(heads),
                "mark": {"type": "point", "shape": "triangle-up", "filled": True, "color": _MUTE},
                "encoding": {
                    "x": x,
                    "y": y,
                    "angle": {"field": "angle", "type": "quantitative", "scale": None},
                },
            },
        ]
    layers += [
        {
            "data": _values(boxes),
            "mark": {"type": "rect", "color": _FILL, "stroke": _MARK, "cornerRadius": 4},
            "encoding": {
                "x": {**x, "field": "left"},
                "x2": {"field": "right"},
                "y": {**y, "field": "top"},
                "y2": {"field": "bottom"},
            },
        },
        {
            "data": _values(boxes),
            "mark": {"type": "text", "color": _INK, "fontSize": 10, "lineBreak": "\n"},
            "encoding": {"x": x, "y": y, "text": {"field": "text"}},
        },
    ]
    return {**size, "layer": layers}


def _box(item_id: str, at: tuple[float, float], half: tuple[float, float], text: str) -> dict:
    (x, y), (w, h) = at, half
    return {
        "item_id": item_id,
        "x": x,
        "y": y,
        "left": x - w,
        "right": x + w,
        "top": y - h,
        "bottom": y + h,
        "text": text,
    }


def _edge(item_id: str, start: tuple[float, float], end: tuple[float, float], aspect: float):
    """A line from ``start`` to ``end``; ``aspect`` is the pixels of a unit of y per unit of x,
    which the angle of the arrow head needs."""
    across, down = end[0] - start[0], (end[1] - start[1]) * aspect
    return {
        "item_id": item_id,
        "x": start[0],
        "y": start[1],
        "x2": end[0],
        "y2": end[1],
        "angle": round(math.degrees(math.atan2(across, -down)), 2),
    }


def _flow(figure: _Figure) -> dict[str, Any]:
    """Steps one under the other. A row with ``branch`` is one of the parts the last step divides
    into, drawn side by side; ``left_out`` lists what leaves the flow after a step."""
    steps = [(i, r) for i, r in enumerate(figure.rows) if not r.get("branch")]
    parts = [(i, r) for i, r in enumerate(figure.rows) if r.get("branch")]
    if not steps:
        raise NotDrawn("the flow has no step")
    layers = len(steps) + bool(parts)
    x, y, size = _canvas(_WIDTH + 80, 80 * layers, (0, 1), (-0.5, layers - 0.5))
    aspect = size["height"] / layers / size["width"]

    def words(row: Mapping[str, Any]) -> str:
        count = f"{said(row.get('rows'))} {figure.unit}".rstrip()
        return f"{_wrapped(row.get('step'), 26, 2)}\n{count}"

    boxes, edges = [], []
    for level, (i, row) in enumerate(steps):
        boxes.append(_box(figure.item_id(i), (0.34, level), (0.2, 0.34), words(row)))
        if level:
            edges.append(
                _edge(figure.item_id(i, "from"), (0.34, level - 0.66), (0.34, level - 0.34), aspect)
            )
        if out := row.get("left_out"):
            text = "\n".join(f"{o.get('step')}: {said(o.get('rows'))}" for o in out)
            boxes.append(_box(figure.item_id(i, "left_out"), (0.8, level + 0.5), (0.19, 0.3), text))
            edges.append(
                _edge(figure.item_id(i, "out"), (0.34, level + 0.5), (0.61, level + 0.5), aspect)
            )
    for j, (i, row) in enumerate(parts):
        at = (j + 0.5) / len(parts)
        half = (min(0.2, 0.46 / len(parts)), 0.34)
        boxes.append(_box(figure.item_id(i), (at, len(steps)), half, words(row)))
        edges.append(
            _edge(
                figure.item_id(i, "from"),
                (0.34, len(steps) - 0.66),
                (at, len(steps) - 0.34),
                aspect,
            )
        )
    return _drawn(boxes, edges, x, y, size)


def _layers(edges: Sequence[tuple[str, str]], nodes: Sequence[str]) -> dict[str, int]:
    """Each node one layer under the deepest node that points to it."""
    depth = dict.fromkeys(nodes, 0)
    for _ in nodes:
        moved = False
        for a, b in edges:
            if depth[b] < depth[a] + 1:
                depth[b], moved = depth[a] + 1, True
        if not moved:
            return depth
    raise NotDrawn("the diagram has a cycle")


def _graph(
    figure: _Figure,
    edges: Sequence[tuple[str, str]],
    nodes: Mapping[str, int],
) -> dict[str, Any]:
    """``nodes`` maps each node's words to the row that names it first."""
    if not nodes or len(nodes) > _MOST_ROWS:
        raise NotDrawn("the diagram has no node or too many nodes to draw")
    depth = _layers(edges, list(nodes))
    layers: dict[int, list[str]] = {}
    for node in nodes:
        layers.setdefault(depth[node], []).append(node)
    wide = max(len(found) for found in layers.values())
    deep = max(layers) + 1
    x, y, size = _canvas(max(_WIDTH, 130 * wide), 90 * deep, (0, 1), (-0.5, deep - 0.5))
    aspect = size["height"] / deep / size["width"]
    at = {
        node: ((i + 1) / (len(found) + 1), float(layer))
        for layer, found in layers.items()
        for i, node in enumerate(found)
    }
    half = (min(0.14, 0.44 / (wide + 1)), 0.26)
    boxes = [
        _box(figure.item_id(row, f"node-{n}"), at[node], half, _wrapped(node, 18, 3))
        for n, (node, row) in enumerate(nodes.items())
    ]
    lines: list[dict[str, Any]] = []
    around = 0
    for n, (a, b) in enumerate(edges):
        item = figure.item_id(n, "edge")
        start, end = (at[a][0], at[a][1] + half[1]), (at[b][0], at[b][1] - half[1])
        if depth[b] - depth[a] == 1:
            lines.append(_edge(item, start, end, aspect))
            continue
        # a line over a layer goes round its side, so no box hides it
        around += 1
        side = 1 if around % 2 else -1
        widest = max(side * at[node][0] for node in nodes if depth[a] < depth[node] < depth[b])
        turn = side * (widest + half[0] + 0.04 * ((around + 1) // 2))
        start, end = (at[a][0] + side * half[0], at[a][1]), (at[b][0] + side * half[0], at[b][1])
        corners = [start, (turn, start[1] + 0.5), (turn, end[1] - 0.5), end]
        for k, (p, q) in enumerate(zip(corners, corners[1:], strict=False)):
            lines.append({**_edge(item, p, q, aspect), "head": k == 2})
    return _drawn(boxes, lines, x, y, size)


def _diagram(figure: _Figure) -> dict[str, Any]:
    nodes: dict[str, int] = {}
    edges = []
    for i, r in enumerate(figure.rows):
        if r.get("from") and r.get("to"):
            edge = (said(r["from"]), said(r["to"]))
            edges.append(edge)
            for node in edge:
                nodes.setdefault(node, i)
    return _graph(figure, edges, nodes)


def _tree(figure: _Figure) -> dict[str, Any]:
    named = {
        r.get("node"): said(r.get("label") or r.get("node")) for r in figure.rows if r.get("node")
    }
    edges = [
        (named[r["parent"]], named[r["node"]])
        for r in figure.rows
        if r.get("node") in named and r.get("parent") in named
    ]
    nodes: dict[str, int] = {}
    for i, r in enumerate(figure.rows):
        if r.get("node") in named:
            nodes.setdefault(named[r["node"]], i)
    return _graph(figure, edges, nodes)


def _table(figure: _Figure) -> dict[str, Any]:
    rows = figure.rows
    if not rows:
        raise NotDrawn("the table has no row")
    if len(rows) > _MOST_ROWS:
        raise NotDrawn("the table is too long to draw; its rows are in the CSV file")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    cells = [
        {
            "item_id": figure.item_id(i, column),
            "row": i,
            "label": _wrapped(column, 18, 2),
            "text": _wrapped(row.get(column), 24, 5),
        }
        for i, row in enumerate(rows)
        for column in columns
    ]
    tall = max(1 + c["text"].count("\n") for c in cells)
    return {
        "width": {"step": 150},
        "height": {"step": 14 * tall + 10},
        "data": _values(cells),
        "mark": {"type": "text", "fontSize": 10, "lineBreak": "\n", "color": _INK},
        "encoding": {
            "x": _category("label", labelAngle=0, orient="top", domain=False, ticks=False),
            "y": {"field": "row", "type": "ordinal", "axis": None},
            "text": {"field": "text"},
        },
    }


_KINDS: dict[str, Callable[[_Figure], dict[str, Any]]] = {
    "bar": _bar,
    "distribution": _distribution,
    "interval": _interval,
    "curve": lambda figure: _points(figure, True),
    "scatter": lambda figure: _points(figure, False),
    "heatmap": _heatmap,
    "flow": _flow,
    "tree": _tree,
    "diagram": _diagram,
    "table": _table,
}


def spec(
    chart: str,
    rows: Sequence[Mapping[str, Any]],
    unit: str,
    title: str,
    *,
    item: str,
    rows_label: str = "",
    references: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The Vega-Lite specification of a figure, ``title`` above it. ``item`` begins the
    ``item_id`` of each mark; ``rows_label`` is the part of the rows the numbers come from."""
    if not chart:
        raise NotDrawn("this story was saved before its figures carried their rows")
    if chart not in _KINDS:
        raise NotDrawn(f"there is no drawing for a {chart} figure")
    figure = _Figure(rows, unit, rows_label if rows_label in ROWS_MEANING else "", references, item)
    body = _KINDS[chart](figure)
    subtitle = ROWS_MEANING[figure.rows_label][0] if figure.rows_label else ""
    return {
        "$schema": SCHEMA,
        "title": {
            "text": _lines(title, 90, 3),
            **({"subtitle": subtitle, "subtitleColor": _MUTE} if subtitle else {}),
        },
        "background": "white",
        "config": _CONFIG,
        "usermeta": {
            "item_id": item,
            "caption": title,
            "unit": unit,
            "rows_label": subtitle,
            "references": [dict(r) for r in references],
        },
        **body,
    }


def render(specification: Mapping[str, Any], fmt: str) -> bytes:
    """The figure of ``specification`` as the bytes of an SVG or a PNG file. It reads no file
    and no address."""
    import vl_convert

    held = dict(specification)
    if fmt == "svg":
        text = vl_convert.vegalite_to_svg(held, vl_version=_VL_VERSION, allowed_base_urls=[])
        return text.encode("utf-8")
    return vl_convert.vegalite_to_png(held, vl_version=_VL_VERSION, scale=2, allowed_base_urls=[])
