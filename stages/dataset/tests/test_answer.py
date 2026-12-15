"""The reading of an answer: which groups are small, what the summary says as a key, and a chart
that is honest and valid for a bar, a time line and a histogram."""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from logos_dataset import answer, charts

SOURCES = [Path(answer.__file__), Path(answer.__file__).with_name("charts.py")]


def _appointments() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_ref": [f"p{i}" for i in range(8)],
            "appointments": [1, 1, 2, 2, 3, 4, 7, 12],
            "n": [400, 300, 120, 40, 12, 4, 3, 1],
        }
    )


def test_a_unit_grain_has_no_small_groups_and_says_so():
    result = _appointments()
    effects = {"grain": {"keys": ["patient_ref"]}}
    got = answer.read_answer(result, {}, 1000, effects, {"patient_ref"})
    assert got["small"] == []
    assert "per_unit" in got["flags"]
    assert "small" not in got["flags"]


def test_a_distribution_of_counts_marks_only_the_groups_under_the_floor():
    result = _appointments()[["appointments", "n"]]
    got = answer.read_answer(result, {}, 1000, {}, set())
    assert got["n_column"] == "n"
    assert got["small"] == ["4", "7", "12"]
    assert "small" in got["flags"]


def test_a_count_that_is_the_measure_flags_nothing_small():
    result = pd.DataFrame({"group": ["a", "b", "c"], "n": [30, 2, 1]})
    got = answer.read_answer(result, {"encodings": {"x": "group", "y": "n"}}, 100, {}, set())
    assert got["small"] == []


def test_the_summary_is_a_key_with_params():
    groups = pd.DataFrame({"g": ["a", "b", "c"], "m": [1.0, 5.0, 3.0], "n": [50, 3, 20]})
    got = answer.read_answer(groups, {}, 100, {}, set())["summary"]
    assert got["key"] == "answer.extremes"
    assert got["params"]["top"] == {"label": "b", "value": 5.0, "n": 3, "small": True}
    assert got["params"]["low"]["label"] == "a"
    single = answer.read_answer(pd.DataFrame({"m": [2.5]}), {}, 100, {}, set())["summary"]
    assert single == {"key": "answer.single", "params": {"y": "m", "value": 2.5}}
    hist = answer.read_answer(
        pd.DataFrame({"w": [1, 2, 3, 4]}), {"chart_type": "histogram", "encodings": {"x": "w"}},
        100, {}, set(),
    )["summary"]  # fmt: skip
    assert hist["key"] == "answer.distribution"
    assert hist["params"]["median"] == 2.5
    wide = pd.DataFrame(np.zeros((100, 3)), columns=list("abc"))
    shape = answer.read_answer(wide, {}, 1000, {}, set())["summary"]
    assert shape == {"key": "answer.shape", "params": {"rows": 100, "columns": 3}}
    for item in (got, single, hist, shape):
        assert set(item) == {"key", "params"}
        assert item["key"] in {
            "answer.extremes", "answer.distribution", "answer.single", "answer.shape"
        }  # fmt: skip


def _draw(result, intent):
    reading = answer.read_answer(result, intent, len(result), {}, set())
    return answer.answer_chart(result, reading, intent, "title", len(result), "all")


def test_a_bar_chart_is_honest_and_valid():
    result = pd.DataFrame({"g": ["a", "b", "c"], "m": [1.0, 5.0, 3.0]})
    spec, problems = _draw(result, {"chart_type": "bar"})
    assert problems == []
    assert spec["mark"] == "bar"


def test_a_line_over_dates_has_a_time_axis():
    result = pd.DataFrame(
        {"week": pd.date_range("2024-01-01", periods=6, freq="W"), "m": [1, 3, 2, 5, 4, 6.0]}
    )
    spec, problems = _draw(result, {"chart_type": "line"})
    assert problems == []
    assert spec["encoding"]["x"]["type"] == "temporal"
    assert {t["field"]: t["type"] for t in spec["encoding"]["tooltip"]}["x"] == "temporal"


def test_a_line_over_text_dates_has_a_time_axis_and_over_numbers_a_number_axis():
    text = pd.DataFrame({"day": ["2024-01-01", "2024-02-01", "2024-03-01"], "m": [1.0, 2.0, 3.0]})
    spec, problems = _draw(text, {"chart_type": "line", "encodings": {"x": "day", "y": "m"}})
    assert problems == [] and spec["encoding"]["x"]["type"] == "temporal"
    numbers = pd.DataFrame({"k": [1, 2, 3], "m": [1.0, 2.0, 3.0]})
    spec, problems = _draw(numbers, {"chart_type": "line", "encodings": {"x": "k", "y": "m"}})
    assert problems == [] and spec["encoding"]["x"]["type"] == "quantitative"


def test_a_histogram_of_whole_numbers_has_a_bar_per_value():
    result = pd.DataFrame({"visits": [1, 1, 2, 2, 2, 3, 5]})
    spec, problems = _draw(result, {"chart_type": "histogram", "encodings": {"x": "visits"}})
    assert problems == []
    bins = spec["vconcat"][0]["data"]["values"]
    assert [b["count"] for b in bins] == [2, 3, 1, 1]


def test_a_histogram_of_many_values_uses_automatic_bins_and_a_box():
    rng = np.random.default_rng(1)
    result = pd.DataFrame({"w": rng.normal(30, 8, 500)})
    spec, problems = _draw(result, {"chart_type": "histogram", "encodings": {"x": "w"}})
    assert problems == []
    assert sum(b["count"] for b in spec["vconcat"][0]["data"]["values"]) == 500
    box = spec["vconcat"][1]["data"]["values"][0]
    assert box["lo"] <= box["q1"] <= box["median"] <= box["q3"] <= box["hi"]


def test_a_result_too_long_to_draw_gives_no_chart():
    result = pd.DataFrame({"g": range(500), "m": range(500)})
    spec, problems = _draw(result, {"chart_type": "bar", "encodings": {"x": "g", "y": "m"}})
    assert spec is None and problems == ["no_chart"]


def test_the_core_holds_no_text_for_a_reader():
    for path in SOURCES[:1]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[À-ỹ]", text)
    tree = ast.parse(SOURCES[0].read_text(encoding="utf-8"))
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    keys = {s for s in strings if isinstance(s, str) and s.startswith("answer.")}
    assert keys == {"answer.extremes", "answer.distribution", "answer.single", "answer.shape"}
    assert charts.lines.__kwdefaults__["x_type"] == "quantitative"


def test_the_project_threshold_sets_which_groups_are_small():
    result = _appointments()[["appointments", "n"]]
    got = answer.read_answer(result, {}, 1000, {}, set(), min_cell=13)
    assert got["small"] == ["3", "4", "7", "12"]
