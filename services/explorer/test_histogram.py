import pandas as pd

import app


def test_a_histogram_is_counted_in_bins_over_every_row():
    ages = pd.DataFrame({"age": list(range(19, 88)) * 60 + ["n/a"]})
    binned = app._bin_histogram(ages, {"chart_type": "Histogram", "encodings": {"x": "age"}})
    rows = binned["rows"]
    assert binned["chart"] == {
        "chart_type": "Bar Chart",
        "encodings": {"x": "age", "y": "count"},
        "config": {},
    }
    assert sum(row["count"] for row in rows) == 69 * 60 == binned["binned"]["rows"]
    assert len(rows) > 200 / 60 and len(rows) <= 30 and len(rows) < len(ages)
    width = binned["binned"]["width"]
    assert width in (1, 2, 5, 10, 20, 50) and rows[0]["age"].startswith(
        str(int(19 // width * width))
    )
    assert "–" in rows[0]["age"]


def test_a_histogram_by_colour_counts_each_group_and_other_charts_are_left_alone():
    frame = pd.DataFrame({"x": [1.5, 2.5, 2.5, 9.0], "y": ["a", "b", "a", "b"]})
    binned = app._bin_histogram(
        frame, {"chart_type": "Histogram", "encodings": {"x": {"field": "x"}, "color": "y"}}
    )
    assert binned["chart"]["encodings"] == {"x": "x", "y": "count", "color": "y"}
    by_group = {}
    for row in binned["rows"]:
        by_group[row["y"]] = by_group.get(row["y"], 0) + row["count"]
    assert by_group == {"a": 2, "b": 2}
    assert app._bin_histogram(frame, {"chart_type": "Bar Chart", "encodings": {"x": "x"}}) is None
    assert (
        app._bin_histogram(frame, {"chart_type": "Histogram", "encodings": {"x": "missing"}})
        is None
    )
    one = app._bin_histogram(
        pd.DataFrame({"v": [3, 3]}), {"chart_type": "Histogram", "encodings": {"x": "v"}}
    )
    assert one["rows"] == [{"v": "3", "count": 2}]


def test_whole_numbers_on_a_step_get_a_bar_per_value():
    scores = pd.DataFrame({"s": [10, 40, 90, 90, 100, 100, 100, None]})
    binned = app._bin_histogram(scores, {"chart_type": "Histogram", "encodings": {"x": "s"}})
    counts = {row["s"]: row["count"] for row in binned["rows"]}
    assert list(counts) == ["10", "20", "30", "40", "50", "60", "70", "80", "90", "100"]
    assert counts["90"] == 2 and counts["100"] == 3 and counts["20"] == 0
    assert binned["binned"] == {"field": "s", "width": 10.0, "start": 10.0, "bins": 10, "rows": 7}
