"""The honesty rules catch a spec that breaks them, and the pinned Vega-Lite 5 schema is checked by
its hash before any spec is checked against it."""

import copy

import pytest

from logos_dataset import charts


def _bars(**kw):
    records = [{"label": "a", "count": 30}, {"label": "b", "count": 12}]
    return charts.bars("levels", records, n=42, part="all", layer="columns", label_title="x", **kw)


def _relation():
    records = [
        {"column": "a", "strength": 9.0, "p_value": 1e-9, "rows": 40, "above_noise": "yes"},
        {"column": "b", "strength": 1.0, "p_value": 0.1, "rows": 40, "above_noise": "no"},
    ]
    return charts.relation("rel", records, 3.0, n=40, part="exploration", layer="outcome", cap=50)


def test_the_builders_give_honest_specs_the_schema_accepts():
    box = {"lo": 1.0, "q1": 2.0, "median": 3.0, "q3": 4.0, "hi": 5.0}
    bins = [{"start": 1.0, "end": 10.0, "count": 5}, {"start": 10.0, "end": 100.0, "count": 2}]
    specs = [
        _bars(),
        _bars(merged=3),
        charts.histogram("h", "x", bins, box, n=7, part="all", layer="columns", log=True),
        charts.group_boxes(
            "g", [{"group": "a", **box}], value_title="x", group_title="g", n=7, part="all",
            layer="relations",
        ),
        charts.stacked_shares(
            "s", [{"group": "a", "level": "u", "share": 0.4, "count": 2}], group_title="g",
            level_title="l", n=5, part="all", layer="relations",
        ),
        charts.count_grid(
            "c", [{"x0": 0, "x1": 1, "y0": 0, "y1": 1, "count": 3}], x_title="a", y_title="b",
            n=3, part="all", layer="relations",
        ),
        charts.matrix(
            "m", [{"a": "u", "b": "v", "value": 0.5}], value_title="r", n=3, part="all",
            layer="relations",
        ),
        charts.lines(
            "l", [{"series": "u", "x": 1, "y": 0.2}], x_title="block", y_title="mean", n=3,
            part="all", layer="time_and_groups",
        ),
        charts.scree(
            "p", [{"component": 1, "share": 0.6, "cumulative": 0.6}], n=3, part="all",
            layer="multivariate",
        ),
        _relation(),
        charts.panels(
            "lineup", [{"panel": 1, "group": "a", "value": 0.3}], group_title="g",
            value_title="share", count=20, n=3, part="exploration", layer="outcome",
        ),
    ]  # fmt: skip
    for spec in specs:
        assert charts.honesty(spec) == []
        assert charts.schema_errors(spec) == []


def _break(spec, path, value):
    spec = copy.deepcopy(spec)
    node = spec
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return spec


@pytest.mark.parametrize(
    ("make", "path", "value", "rule"),
    [
        (_bars, ("encoding", "x", "scale"), {"zero": False}, "bar_not_from_zero"),
        (_bars, ("encoding", "x", "scale"), {"domain": [10, 40]}, "bar_not_from_zero"),
        (_bars, ("encoding", "x", "scale"), {"type": "log"}, "bar_not_from_zero"),
        (_bars, ("title", "subtitle"), [], "no_n_or_part"),
        (_bars, ("usermeta", "logos", "part"), "some rows", "no_n_or_part"),
        (_bars, ("usermeta", "logos", "merged_levels"), 4, "merged_without_note"),
        (_bars, ("data",), {"url": "table.csv"}, "external_data"),
        (_bars, ("data", "values"), [{"age": 41, "job": "admin"}], "unknown_field"),
        (_relation, ("resolve",), {"scale": {"x": "independent"}}, "dual_axis"),
    ],
)
def test_a_spec_that_breaks_a_rule_is_caught(make, path, value, rule):
    broken = charts.honesty(_break(make(), path, value))
    assert any(line.startswith(rule) for line in broken), broken
