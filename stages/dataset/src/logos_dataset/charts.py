"""Vega-Lite specifications built from summary numbers, the honesty rules they must keep, and their
check against the pinned Vega-Lite 5 schema.

A spec never carries a row of the table: its data are counts, shares, quantiles or the edges of
bins and grid cells, each record keyed by generic names (``label``, ``count``, ``start``...), so a
column of the table never names a field. Points of two numbers are drawn as a grid of counts.

The honesty rules, checked in code on every spec (``honesty``):

- a bar's length starts at 0 (no ``zero: false``, no domain that starts elsewhere, no log axis);
- an axis on a log scale says so in its title ("log scale");
- the subtitle states n and which rows were read (all rows or the exploration part);
- no layer gives two quantities two y (or x) axes;
- no pie with more than three parts;
- levels merged into "other" are counted in the subtitle;
- data are inline, at most ``MAX_VALUES`` records, each field one of ``FIELDS``.

The schema is Vega-Lite 5.23.0, kept in the package and checked by its sha256 before use."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

Spec = dict[str, Any]

SCHEMA_VERSION = "5.23.0"
SCHEMA_URL = f"https://vega.github.io/schema/vega-lite/v{SCHEMA_VERSION}.json"
SCHEMA_FILE = Path(__file__).parent / "schemas" / f"vega-lite-v{SCHEMA_VERSION}.json"
SCHEMA_SHA256 = "1aeeda8aa44dcce60f6b6fb7d8b650487e3e389a8284a2040e590be9a4c7610e"

PART_WORDS = {"all": "all rows", "exploration": "exploration part"}
LOG_WORDS = "log scale"
#: The most data records one spec may carry: a spec holds summaries, never the rows of a table.
MAX_VALUES = 2000
#: The fields a data record may hold: names of summaries, never the name of a column.
FIELDS = frozenset(
    {
        "label", "count", "share", "kind", "start", "end", "lo", "q1", "median", "q3", "hi",
        "group", "level", "x0", "x1", "y0", "y1", "a", "b", "value", "series", "x", "y",
        "component", "cumulative", "column", "strength", "p_value", "rows", "above_noise",
        "capped", "noise_bar", "panel",
    }
)  # fmt: skip
WIDTH = 360


class SchemaChanged(RuntimeError):
    """The schema file is not the pinned one."""


# ---- numbers as JSON ----------------------------------------------------------------------------


def num(value: Any, digits: int = 6) -> float | int | None:
    """A number JSON can hold: ints stay ints, floats are rounded to ``digits`` significant
    digits, a missing or infinite value is None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) or (hasattr(value, "dtype") and "int" in str(value.dtype)):
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        return None
    if value == 0:
        return 0.0
    return float(f"{value:.{digits}g}")


def merged_note(merged: int) -> str:
    return f"{merged} rare level{'' if merged == 1 else 's'} merged into “other”"


def _base(
    title: str, n: int, part: str, layer: str, notes: list[str] | None = None, **meta: Any
) -> Spec:
    subtitle = [f"n = {n:,} · {PART_WORDS[part]}", *(notes or [])]
    merged = int(meta.get("merged_levels", 0))
    if merged:
        subtitle.append(merged_note(merged))
    return {
        "$schema": SCHEMA_URL,
        "title": {"text": title, "subtitle": subtitle},
        "usermeta": {"logos": {"n": int(n), "part": part, "layer": layer, **meta}},
    }


def _values(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"values": [{k: _jsonable(v) for k, v in r.items()} for r in records]}


def _jsonable(value: Any) -> Any:
    if isinstance(value, str) or value is None:
        return value
    return num(value)


def _length(field: str, title: str, fmt: str | None = None) -> dict[str, Any]:
    """The quantitative channel along which a bar grows: it starts at 0."""
    out: dict[str, Any] = {
        "field": field,
        "type": "quantitative",
        "title": title,
        "scale": {"zero": True},
    }
    if fmt:
        out["axis"] = {"format": fmt}
    return out


# ---- builders -----------------------------------------------------------------------------------


def bars(
    title: str,
    records: list[dict[str, Any]],
    *,
    n: int,
    part: str,
    layer: str,
    label_title: str,
    value_title: str = "rows",
    value: str = "count",
    fmt: str | None = None,
    color: str | None = None,
    merged: int = 0,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """Horizontal bars, one per ``label``, in the order given, each as long as its ``value``."""
    spec = _base(title, n, part, layer, notes, merged_levels=merged, **meta)
    encoding: dict[str, Any] = {
        "y": {
            "field": "label",
            "type": "nominal",
            "sort": [r["label"] for r in records if "label" in r],
            "title": label_title,
        },
        "x": _length(value, value_title, fmt),
        "tooltip": [{"field": k, "type": _kind(records, k)} for k in records[0]] if records else [],
    }
    if color:
        encoding["color"] = {"field": color, "type": "nominal"}
        encoding["y"]["sort"] = list(dict.fromkeys(r["label"] for r in records))
    spec.update({"width": WIDTH, "data": _values(records), "mark": "bar", "encoding": encoding})
    return spec


def _kind(records: list[dict[str, Any]], key: str) -> str:
    sample = next((r[key] for r in records if r.get(key) is not None), None)
    return "nominal" if isinstance(sample, str) or sample is None else "quantitative"


def _box_layers(axis: str, group: str | None) -> list[dict[str, Any]]:
    """A box drawn from its summary numbers: a rule from ``lo`` to ``hi``, a bar from ``q1`` to
    ``q3`` and a tick at the median."""
    other = {"y": {"field": group, "type": "nominal", "title": None}} if group else {}
    q = {"type": "quantitative"}
    return [
        {
            "mark": "rule",
            "encoding": {axis: {"field": "lo", **q}, f"{axis}2": {"field": "hi"}, **other},
        },
        {
            "mark": {"type": "bar", "size": 14},
            "encoding": {axis: {"field": "q1", **q}, f"{axis}2": {"field": "q3"}, **other},
        },
        {
            "mark": {"type": "tick", "color": "white", "size": 14},
            "encoding": {axis: {"field": "median", **q}, **other},
        },
    ]


def histogram(
    title: str,
    column: str,
    bins: list[dict[str, Any]],
    box: dict[str, Any],
    *,
    n: int,
    part: str,
    layer: str,
    log: bool = False,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """Bars over the bins (``start``, ``end``, ``count``) and below them a box of the same
    column (``lo``, ``q1``, ``median``, ``q3``, ``hi``), on one shared axis."""
    spec = _base(title, n, part, layer, notes, log_scale=log, **meta)
    axis_title = f"{column} ({LOG_WORDS})" if log else column
    scale = {"type": "log"} if log else {"zero": False}
    hist = {
        "width": WIDTH,
        "height": 160,
        "data": _values(bins),
        "mark": "bar",
        "encoding": {
            "x": {"field": "start", "type": "quantitative", "title": axis_title, "scale": scale},
            "x2": {"field": "end"},
            "y": _length("count", "rows"),
            "tooltip": [
                {"field": "start", "type": "quantitative"},
                {"field": "end", "type": "quantitative"},
                {"field": "count", "type": "quantitative"},
            ],
        },
    }
    whisker = {
        "width": WIDTH,
        "height": 30,
        "data": _values([box]),
        "layer": _box_layers("x", None),
        "encoding": {"x": {"title": axis_title, "scale": scale}},
    }
    spec.update({"vconcat": [hist, whisker], "resolve": {"scale": {"x": "shared"}}})
    return spec


def group_boxes(
    title: str,
    records: list[dict[str, Any]],
    *,
    value_title: str,
    group_title: str,
    n: int,
    part: str,
    layer: str,
    merged: int = 0,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """One box per ``group`` (``lo``, ``q1``, ``median``, ``q3``, ``hi``)."""
    spec = _base(title, n, part, layer, notes, merged_levels=merged, **meta)
    layers = _box_layers("x", "group")
    for unit in layers:
        unit["encoding"]["y"]["sort"] = [r["group"] for r in records]
        unit["encoding"]["y"]["title"] = group_title
    layers[0]["encoding"]["x"]["title"] = value_title
    layers[0]["encoding"]["x"]["scale"] = {"zero": False}
    spec.update({"width": WIDTH, "data": _values(records), "layer": layers})
    return spec


def stacked_shares(
    title: str,
    records: list[dict[str, Any]],
    *,
    group_title: str,
    level_title: str,
    n: int,
    part: str,
    layer: str,
    merged: int = 0,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """For each ``group`` a bar from 0 to 1, split into the shares of each ``level``."""
    spec = _base(title, n, part, layer, notes, merged_levels=merged, **meta)
    spec.update(
        {
            "width": WIDTH,
            "data": _values(records),
            "mark": "bar",
            "encoding": {
                "y": {
                    "field": "group",
                    "type": "nominal",
                    "title": group_title,
                    "sort": list(dict.fromkeys(r["group"] for r in records)),
                },
                "x": {**_length("share", "share of the group's rows", ".0%"), "stack": "zero"},
                "color": {"field": "level", "type": "nominal", "title": level_title},
                "tooltip": [
                    {"field": "group", "type": "nominal"},
                    {"field": "level", "type": "nominal"},
                    {"field": "share", "type": "quantitative", "format": ".1%"},
                    {"field": "count", "type": "quantitative"},
                ],
            },
        }
    )
    return spec


def count_grid(
    title: str,
    cells: list[dict[str, Any]],
    *,
    x_title: str,
    y_title: str,
    n: int,
    part: str,
    layer: str,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """Two numbers as a grid of counts: one rectangle per cell (``x0``, ``x1``, ``y0``, ``y1``)
    shaded by its ``count``. No point of the table is sent."""
    spec = _base(title, n, part, layer, notes, **meta)
    q = {"type": "quantitative"}
    spec.update(
        {
            "width": WIDTH,
            "height": WIDTH,
            "data": _values(cells),
            "mark": "rect",
            "encoding": {
                "x": {"field": "x0", **q, "title": x_title, "scale": {"zero": False}},
                "x2": {"field": "x1"},
                "y": {"field": "y0", **q, "title": y_title, "scale": {"zero": False}},
                "y2": {"field": "y1"},
                "color": {"field": "count", **q, "title": "rows"},
                "tooltip": [{"field": "count", **q}],
            },
        }
    )
    return spec


def matrix(
    title: str,
    cells: list[dict[str, Any]],
    *,
    value_title: str,
    n: int,
    part: str,
    layer: str,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """A square of pairs (``a``, ``b``) shaded by ``value`` from -1 to 1."""
    spec = _base(title, n, part, layer, notes, **meta)
    order = list(dict.fromkeys(c["a"] for c in cells))
    spec.update(
        {
            "width": WIDTH,
            "height": WIDTH,
            "data": _values(cells),
            "mark": "rect",
            "encoding": {
                "x": {"field": "a", "type": "nominal", "sort": order, "title": None},
                "y": {"field": "b", "type": "nominal", "sort": order, "title": None},
                "color": {
                    "field": "value",
                    "type": "quantitative",
                    "title": value_title,
                    "scale": {"domain": [-1, 1], "scheme": "redblue"},
                },
                "tooltip": [
                    {"field": "a", "type": "nominal"},
                    {"field": "b", "type": "nominal"},
                    {"field": "value", "type": "quantitative", "format": ".2f"},
                ],
            },
        }
    )
    return spec


def lines(
    title: str,
    records: list[dict[str, Any]],
    *,
    x_title: str,
    y_title: str,
    n: int,
    part: str,
    layer: str,
    x_type: Literal["quantitative", "temporal"] = "quantitative",
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """One line per ``series`` through (``x``, ``y``); ``x`` is a number or, if temporal, a date."""
    spec = _base(title, n, part, layer, notes, **meta)
    spec.update(
        {
            "width": WIDTH,
            "data": _values(records),
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {"field": "x", "type": x_type, "title": x_title},
                "y": {
                    "field": "y",
                    "type": "quantitative",
                    "title": y_title,
                    "scale": {"zero": False},
                },
                "color": {"field": "series", "type": "nominal", "title": None},
                "tooltip": [
                    {"field": "series", "type": "nominal"},
                    {"field": "x", "type": x_type},
                    {"field": "y", "type": "quantitative", "format": ".2f"},
                ],
            },
        }
    )
    return spec


def scree(
    title: str, records: list[dict[str, Any]], *, n: int, part: str, layer: str, **meta: Any
) -> Spec:
    """The share of the spread each component holds (bars) and the running total (line), on
    one axis of shares."""
    spec = _base(title, n, part, layer, **meta)
    x = {"field": "component", "type": "ordinal", "title": "component"}
    spec.update(
        {
            "width": WIDTH,
            "data": _values(records),
            "layer": [
                {
                    "mark": "bar",
                    "encoding": {
                        "x": x,
                        "y": _length("share", "share of the spread", ".0%"),
                    },
                },
                {
                    "mark": {"type": "line", "point": True, "color": "black"},
                    "encoding": {"x": x, "y": {"field": "cumulative", "type": "quantitative"}},
                },
            ],
        }
    )
    return spec


def relation(
    title: str,
    records: list[dict[str, Any]],
    bar: float | None,
    *,
    n: int,
    part: str,
    layer: str,
    cap: float,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """One bar per ``column``, as long as its ``strength`` (-log10 of its p value, drawn at most
    at ``cap``), and a rule at the noise bar."""
    spec = _base(title, n, part, layer, notes, **meta)
    order = [r["column"] for r in records]
    y = {"field": "column", "type": "nominal", "sort": order, "title": None}
    layers: list[dict[str, Any]] = [
        {
            "data": _values(records),
            "mark": "bar",
            "encoding": {
                "y": y,
                "x": {
                    **_length("strength", "-log10 p value (higher: further from chance)"),
                    "scale": {"zero": True, "domain": [0, cap]},
                },
                "color": {
                    "field": "above_noise",
                    "type": "nominal",
                    "title": "beats the noise bar",
                },
                "tooltip": [
                    {"field": "column", "type": "nominal"},
                    {"field": "p_value", "type": "quantitative", "format": ".2e"},
                    {"field": "rows", "type": "quantitative"},
                    {"field": "capped", "type": "nominal"},
                ],
            },
        }
    ]
    if bar is not None:
        layers.append(
            {
                "data": _values([{"noise_bar": bar}]),
                "mark": {"type": "rule", "color": "black", "strokeDash": [4, 4]},
                "encoding": {"x": {"field": "noise_bar", "type": "quantitative"}},
            }
        )
    spec.update({"width": WIDTH, "layer": layers})
    return spec


def panels(
    title: str,
    records: list[dict[str, Any]],
    *,
    group_title: str,
    value_title: str,
    count: int,
    n: int,
    part: str,
    layer: str,
    fmt: str | None = None,
    notes: list[str] | None = None,
    **meta: Any,
) -> Spec:
    """Small bar charts side by side, one per ``panel``, on shared axes."""
    spec = _base(title, n, part, layer, notes, panels=count, **meta)
    order = list(dict.fromkeys(r["group"] for r in records))
    spec.update(
        {
            "data": _values(records),
            "columns": 5,
            "facet": {"field": "panel", "type": "ordinal", "title": None},
            "spec": {
                "width": 120,
                "height": 90,
                "mark": "bar",
                "encoding": {
                    "x": {"field": "group", "type": "ordinal", "sort": order, "title": group_title},
                    "y": _length("value", value_title, fmt),
                },
            },
        }
    )
    return spec


# ---- the rules ----------------------------------------------------------------------------------


def _units(node: Spec, data: Any = None) -> Iterator[tuple[Spec, Any]]:
    """Every view with a mark, with the data it draws (its own or the nearest parent's)."""
    data = node.get("data", data)
    if "mark" in node:
        yield node, data
    for key in ("layer", "vconcat", "hconcat", "concat"):
        for child in node.get(key, []):
            yield from _units(child, data)
    if isinstance(node.get("spec"), dict):
        yield from _units(node["spec"], data)


def _nodes(node: Spec) -> Iterator[Spec]:
    yield node
    for key in ("layer", "vconcat", "hconcat", "concat"):
        for child in node.get(key, []):
            yield from _nodes(child)
    if isinstance(node.get("spec"), dict):
        yield from _nodes(node["spec"])


def _mark(unit: Spec) -> str:
    mark = unit["mark"]
    return mark if isinstance(mark, str) else mark.get("type", "")


def _title(channel: dict[str, Any], parent: dict[str, Any]) -> str:
    for source in (channel, parent):
        axis = source.get("axis")
        if isinstance(axis, dict) and axis.get("title"):
            return str(axis["title"])
        if source.get("title"):
            return str(source["title"])
    return ""


def _scale(channel: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    return {**(parent.get("scale") or {}), **(channel.get("scale") or {})}


def data_values(spec: Spec) -> list[dict[str, Any]]:
    """Every inline data record of the spec."""
    found: list[dict[str, Any]] = []
    for node in _nodes(spec):
        data = node.get("data")
        if isinstance(data, dict):
            found += list(data.get("values", []))
    return found


def honesty(spec: Spec) -> list[str]:
    """The honesty rules ``spec`` breaks, one line each; none for an honest spec."""
    broken: list[str] = []
    meta = (spec.get("usermeta") or {}).get("logos") or {}
    n, part = meta.get("n"), meta.get("part")
    title = spec.get("title") if isinstance(spec.get("title"), dict) else {}
    subtitle = title.get("subtitle") or []
    subtitle = [subtitle] if isinstance(subtitle, str) else list(subtitle)
    said = " ".join(subtitle)
    if not isinstance(n, int) or part not in PART_WORDS:
        broken.append("no_n_or_part: usermeta.logos holds no n or no part")
    elif f"n = {n:,}" not in said or PART_WORDS[part] not in said:
        broken.append("no_n_or_part: the subtitle does not state n and the rows read")
    merged = int(meta.get("merged_levels") or 0)
    if merged and merged_note(merged) not in said:
        broken.append("merged_without_note: merged levels are not counted in the subtitle")
    for node in _nodes(spec):
        resolve = (node.get("resolve") or {}).get("scale") or {}
        if "layer" in node and any(resolve.get(ch) == "independent" for ch in ("x", "y")):
            broken.append("dual_axis: a layer gives its quantities independent axes")
        data = node.get("data")
        if isinstance(data, dict) and "url" in data:
            broken.append("external_data: a spec carries its data inline, never by url")
    parents: dict[int, dict[str, Any]] = {}
    for node in _nodes(spec):
        for child in node.get("layer", []):
            parents[id(child)] = node.get("encoding") or {}
    for unit, data in _units(spec):
        encoding = unit.get("encoding") or {}
        inherited = parents.get(id(unit), {})
        mark = _mark(unit)
        for ch in ("x", "y"):
            channel = encoding.get(ch)
            if not isinstance(channel, dict):
                continue
            parent = inherited.get(ch) or {}
            scale = _scale(channel, parent)
            if scale.get("type") in ("log", "symlog") and LOG_WORDS not in _title(channel, parent):
                broken.append(f"log_without_label: the {ch} axis is on a log scale untitled so")
            ranged = f"{ch}2" in encoding or channel.get("bin")
            if mark == "bar" and channel.get("type") == "quantitative" and not ranged:
                domain = scale.get("domain")
                starts = isinstance(domain, list) and domain and domain[0] not in (0, None)
                if scale.get("zero") is False or starts or scale.get("type") in ("log", "symlog"):
                    broken.append(f"bar_not_from_zero: the bars' {ch} axis does not start at 0")
        if mark == "arc":
            values = data.get("values", []) if isinstance(data, dict) else []
            if len(values) > 3:
                broken.append(f"pie_over_three: a pie of {len(values)} parts")
    fields = {k for record in data_values(spec) for k in record}
    if fields - FIELDS:
        unknown = ", ".join(sorted(fields - FIELDS)[:3])
        broken.append(f"unknown_field: data records hold fields no summary uses ({unknown})")
    if len(data_values(spec)) > MAX_VALUES:
        broken.append(f"too_many_values: more than {MAX_VALUES} records, which no summary needs")
    return broken


# ---- the schema ---------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _validator() -> Any:
    from jsonschema import Draft7Validator

    raw = SCHEMA_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SCHEMA_SHA256:
        raise SchemaChanged(f"{SCHEMA_FILE.name} is not the pinned Vega-Lite {SCHEMA_VERSION}")
    return Draft7Validator(json.loads(raw))


def schema_errors(spec: Spec) -> list[str]:
    """Where ``spec`` breaks the pinned Vega-Lite 5 schema; none for a valid spec."""
    found = []
    if spec.get("$schema") != SCHEMA_URL:
        found.append(f"$schema is not {SCHEMA_URL}")
    for error in _validator().iter_errors(spec):
        path = "/".join(str(p) for p in error.absolute_path)
        found.append(f"{path or '<top>'}: {error.message[:200]}")
    return found
