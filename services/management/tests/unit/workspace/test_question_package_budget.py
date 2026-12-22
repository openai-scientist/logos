"""question_read_data keeps the data handoff within the model's context window."""

import json

from management.workspace.question.agent import (
    PACKAGE_CHARS,
    PACKAGE_ITEMS,
    fit_leads,
    fit_package,
)
from management.workspace.readable import LEVELS, OBJECT_CHARS, chars, fit_object, short_levels


def _finding(n: int) -> dict:
    return {
        "id": f"finding-{n}",
        "columns": ["customer_state", "order_status"],
        "status": "signal",
        "counts": {"rows": 1000 + n},
        "statistics": {"p_value": 0.01, "detail": "x" * 400},
    }


def test_a_small_package_goes_whole():
    package = {"findings_by_kind": {"drift": [_finding(1)]}, "limitations": ["few rows"]}
    assert fit_package(package) is package


def test_a_large_package_goes_as_a_map_of_its_parts():
    package = {
        "findings_by_kind": {"drift": [_finding(n) for n in range(500)]},
        "mined": {f"state=SP#{n}": "x" * 300 for n in range(800)},
        "patterns": [
            {"id": f"p{n}", "description": "y" * 500, "data": list(range(50))} for n in range(300)
        ],
        "outcome": "order_status",
    }
    assert len(json.dumps(package)) > PACKAGE_CHARS

    fitted = fit_package(package)

    assert fitted["whole"] is False
    assert "read_input" in fitted["how_to_read"]
    drift = fitted["findings_by_kind"]["drift"]
    assert drift["count"] == 500
    assert drift["left_out"] == 500 - PACKAGE_ITEMS
    assert drift["items"][0]["id"] == "finding-0"
    assert fitted["mined"]["count"] == 800
    assert "data" not in fitted["patterns"]["items"][0]
    assert fitted["outcome"] == "order_status"
    assert len(json.dumps(fitted)) < PACKAGE_CHARS


def test_many_leads_are_counted_and_named():
    leads = {f"lead-{n}": "z" * 200 for n in range(1000)}
    fitted = fit_leads(leads)
    assert fitted["count"] == 1000
    assert len(fitted["items"]) == PACKAGE_ITEMS
    assert fit_leads(["a", "b"]) == ["a", "b"]


def test_an_outcome_with_a_level_per_row_is_cut_to_its_commonest():
    counts = {
        "levels": {f"2016-10-11 13:{n}": 1 for n in range(95_000)} | {"2017-01-01": 9},
        "n_rows": 99_441,
    }
    short = short_levels([{"counts": counts, "columns": ["delivered_at"]}])[0]
    assert short["counts"]["n_rows"] == 99_441
    assert short["counts"]["levels"]["2017-01-01"] == 9
    assert short["counts"]["levels"]["(levels left out)"] == 95_001 - LEVELS
    assert len(json.dumps(short)) < 2_000


def test_few_levels_and_other_tables_stay_whole():
    counts = {"levels": {"delivered": 10, "canceled": 2}, "names": {str(n): "x" for n in range(90)}}
    assert short_levels(counts) == counts


def test_an_object_of_any_shape_stays_within_what_a_model_reads():
    row = {"id": "f", "text": "x" * 500}
    shapes = [
        {"summary": "kept", "findings": [row] * 9_000, "looks": [row] * 3_000},
        {"product": {"facts": {"findings": [row] * 9_000}}, "summary": "kept"},
        [row] * 9_000,
        "x" * 900_000,
    ]
    for data in shapes:
        assert chars(fit_object(data)) <= OBJECT_CHARS
    fitted = fit_object(shapes[0])
    assert fitted["summary"] == "kept"
    assert fitted["whole"] is False
    assert "topic" in fitted["how_to_read_the_rest"]
    assert fitted["findings" if "findings" in fitted else "left_out_characters"]


def test_an_object_that_fits_is_read_as_it_is():
    data = {"summary": "small", "levels": {"a": 1}}
    assert fit_object(data) == data
