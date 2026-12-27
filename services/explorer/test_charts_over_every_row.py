import numpy as np
import pandas as pd
import pytest

import app


def _table(rows: int = 480) -> pd.DataFrame:
    hours = np.linspace(4, 10, rows)
    return pd.DataFrame(
        {
            "office": ["East", "North", "South"] * (rows // 3),
            "hours": hours,
            "ms": 350 - 10 * hours,
        }
    )


def test_a_box_plot_is_summed_up_over_every_row():
    chart = {"chart_type": "Boxplot", "encodings": {"x": "office", "y": "ms"}, "config": {}}
    out = app._box_summary(_table(), chart)
    assert [row["office"] for row in out["rows"]] == ["East", "North", "South"]
    assert sum(row["rows"] for row in out["rows"]) == 480
    assert out["rows"][0]["highest"] == 310
    assert out["chart"]["config"]["measure"] == "ms"
    # lying on its side it is the same chart
    turned = {"chart_type": "Boxplot", "encodings": {"x": "ms", "y": "office"}}
    assert app._box_summary(_table(), turned)["rows"] == out["rows"]
    assert app._box_summary(_table(), {**chart, "chart_type": "Bar Chart"}) is None
    assert app._box_summary(_table(), {**chart, "encodings": {"x": "hours", "y": "ms"}}) is None


def test_a_trend_line_is_fitted_over_every_row_and_keeps_the_rows_as_they_are():
    chart = {"chart_type": "Regression", "encodings": {"x": "hours", "y": "ms"}, "config": {}}
    out = app._point_summary(_table(), chart, whole_table=False)
    assert "rows" not in out
    (trend,) = out["chart"]["config"]["trends"]
    assert trend["label"] is None and trend["count"] == 480
    assert abs(trend["slope"] + 10) < 1e-6 and trend["explained"] > 0.999
    assert len(trend["line"]) == 2
    curved = {**chart, "config": {"regressionMethod": "quad"}}
    (trend,) = app._point_summary(_table(), curved, whole_table=False)["chart"]["config"]["trends"]
    assert trend["slope"] is None and len(trend["line"]) == app.TREND_POINTS


def test_points_that_are_the_table_itself_are_averaged_and_never_shown_one_by_one():
    encodings = {"x": "hours", "y": "ms", "color": "office"}
    chart = {"chart_type": "Scatter Plot", "encodings": encodings}
    assert app._point_summary(_table(), chart, whole_table=False) is None
    out = app._point_summary(_table(), chart, whole_table=True)
    assert len(out["rows"]) == 3 * app.AVERAGED_POINTS
    assert sum(row["rows_averaged"] for row in out["rows"]) == 480
    assert min(row["rows_averaged"] for row in out["rows"]) >= app.AVERAGED_ROWS
    assert out["chart"]["config"]["averaged"] is True
    assert app._point_summary(_table().head(6), chart, whole_table=True) is None


def test_a_summed_up_box_plot_can_be_drawn_for_its_insight():
    vl_convert = pytest.importorskip("vl_convert")
    chart = {"chart_type": "Boxplot", "encodings": {"x": "office", "y": "ms"}, "config": {}}
    out = app._box_summary(_table(), chart)
    spec = {**app._box_spec(out["chart"]), "data": {"values": out["rows"]}}
    assert vl_convert.vegalite_to_png(spec)[:4] == b"\x89PNG"


def test_the_explanation_is_told_what_the_chart_draws():
    chart = {"chart_type": "Regression", "encodings": {"x": "hours", "y": "ms"}, "config": {}}
    out = app._point_summary(_table(), chart, whole_table=True)
    prompt = str(app._explain_messages("How?", {"chart": out["chart"]}, out["rows"]))
    assert "ms changes by -10 for each 1 more of hours" in prompt
    assert "fitted over 480 rows" in prompt and "average of rows_averaged" in prompt
    assert "Chart:" not in str(app._explain_messages("How?", {}, out["rows"]))


def test_one_column_is_one_box_and_its_unusual_values_are_counted():
    ages = pd.DataFrame({"age": [30, 31, 32, 33, 34, 35, 36, 200]})
    out = app._box_summary(ages, {"chart_type": "Boxplot", "encodings": {"y": "age"}})
    (row,) = out["rows"]
    assert row["group"] == "All rows" and row["rows"] == 8 and row["unusual_rows"] == 1
    assert out["chart"]["encodings"] == {"x": "group", "y": "median"}
    assert "unusual_rows counts" in app._chart_facts(out["chart"])
