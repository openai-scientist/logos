import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from logos_tables.screening.distribution import expected_zero_share, whipple
from tests.screening_args import build

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "screening_reference.json").read_text(encoding="utf-8")
)["shape"]
TABLE = pd.DataFrame(REFERENCE["table"])
NUMERIC = ["inflated", "overdispersed", "capped", "heaped", "plain", "likert"]


def call(**more) -> dict:
    return build(**{"numeric": NUMERIC, **more})


def answer(frame=TABLE, args=None) -> dict:
    return screening(frame, args or call())["screening"]


def hits(check_id: str, frame=TABLE, args=None) -> dict:
    found = answer(frame, args)["findings"]
    return {f["columns"][0]: f for f in found if f["check_id"] == check_id}


@pytest.mark.parametrize("column", ["inflated", "overdispersed"])
def test_the_share_of_zeros_expected_from_the_values_above_zero_matches_r(column):
    got = expected_zero_share(TABLE[column].to_numpy(dtype=float))
    assert got == pytest.approx(REFERENCE[f"{column}_expected"], abs=2e-3)


def test_the_ceiling_share_matches_r_and_a_cap_that_is_the_mode_stays_above_any_threshold():
    found = answer()["findings"]
    [ceiling] = [
        f for f in found if f["check_id"] == "floor_ceiling" and f["columns"] == ["capped"]
    ]
    assert ceiling["statistic"]["name"] == "ceiling_share"
    assert ceiling["statistic"]["value"] == pytest.approx(REFERENCE["ceiling_share"], abs=1e-6)
    # the cap at 80 holds more rows than any other value: the data shows the pile itself
    above = call(floor_ceiling_share=REFERENCE["ceiling_share"] + 0.01)
    assert "capped" in hits("floor_ceiling", args=above)


def _continuous(n: int, seed: int) -> np.ndarray:
    return np.round(np.random.default_rng(seed).normal(50, 10, n), 3)


def test_a_few_percent_of_rows_capped_at_the_top_is_a_ceiling_below_the_share():
    values = _continuous(2000, 1)
    values[:100] = 90.0  # 5% at one value above every other: a top-coded column
    values = np.minimum(values, 90.0)
    found = hits("floor_ceiling", pd.DataFrame({"price": values}), call(numeric=["price"]))
    assert found["price"]["statistic"]["name"] == "ceiling_share"
    assert found["price"]["counts"]["n_at_end"] >= 100


def test_a_continuous_column_with_no_pile_at_an_end_has_no_floor_or_ceiling():
    frame = pd.DataFrame({"weight": _continuous(2000, 2)})
    assert "weight" not in hits("floor_ceiling", frame, call(numeric=["weight"]))


def test_an_end_that_ties_another_value_for_the_most_rows_is_not_a_pile_of_its_own():
    values = np.repeat(np.arange(1.0, 11.0), 20)  # ten levels, 20 rows each: no end stands out
    frame = pd.DataFrame({"score": values})
    assert "score" not in hits("floor_ceiling", frame, call(numeric=["score"]))


def test_an_outcome_reports_its_few_zeros_and_the_same_values_elsewhere_report_none():
    rng = np.random.default_rng(3)
    grade = rng.integers(5, 20, 650)
    grade[:15] = 0
    frame = pd.DataFrame({"grade": grade, "other": rng.integers(5, 20, 650)})
    both = call(numeric=["grade", "other"], outcomes=["grade"])
    found = answer(frame, both)["findings"]
    [floor] = [
        f
        for f in found
        if f["check_id"] == "floor_ceiling"
        and f["columns"] == ["grade"]
        and f["statistic"]["name"] == "floor_share"
    ]
    assert floor["counts"]["n_at_end"] == 15
    plain = call(numeric=["grade", "other"])
    assert "grade" not in hits("floor_ceiling", frame, plain)


@pytest.mark.parametrize(
    ("ends", "bounds", "n_at_floor"),
    [
        ([], None, None),  # a continuous outcome: its one lowest row is no floor
        ([2.5] * 8, None, 8),  # eight rows hold the lowest value: a pile
        ([], (2.5, 9.0), None),  # control: a declared bound that no row reaches is no pile
        ([2.5], (2.5, 9.0), 1),  # one row at a declared bound is a pile
    ],
)
def test_an_outcome_end_is_reported_when_a_bound_or_a_pile_holds_rows_there(
    ends, bounds, n_at_floor
):
    values = np.random.default_rng(8).normal(6, 1, 400).clip(3, 8.5).round(3)
    values = np.concatenate([values[values > 2.5][: 400 - len(ends)], ends])
    frame = pd.DataFrame({"y": values})
    args = call(numeric=["y"], outcomes=["y"], **({"bounds": {"y": bounds}} if bounds else {}))
    found = [
        f
        for f in answer(frame, args)["findings"]
        if f["check_id"] == "floor_ceiling" and f["statistic"]["name"] == "floor_share"
    ]
    if n_at_floor is None:
        assert found == []
    else:
        [floor] = found
        hidden = n_at_floor < args["min_cell"]
        assert floor["counts"]["n_at_end"] == (None if hidden else n_at_floor)


def test_an_outcome_that_is_zero_beside_a_positive_earlier_measure_is_named_and_nothing_else_is():
    rng = np.random.default_rng(5)
    first = rng.integers(8, 18, 400)
    last = first.copy()
    last[:20] = 0
    first[12:20] = 0  # control: a 0 beside an earlier 0 is no missing value
    frame = pd.DataFrame({"first": first, "last": last})
    args = call(numeric=["first", "last"], outcomes=["last"], earlier={"last": ["first"]})
    found = answer(frame, args)["findings"]
    [named] = [f for f in found if f["check_id"] == "outcome_zero_missing"]
    assert named["columns"] == ["last", "first"]
    assert named["counts"]["n_zero"] == 12
    bare = call(numeric=["first", "last"], outcomes=["last"])  # no earlier column: not judged
    assert "last" not in hits("outcome_zero_missing", frame, bare)
    skipped = [
        s for s in answer(frame, bare)["not_applicable"] if s["check_id"] == "outcome_zero_missing"
    ]
    assert skipped == [
        {"check_id": "outcome_zero_missing", "columns": ["last"], "reason": "no_earlier_measure"}
    ]
    clean = pd.DataFrame({"first": first, "last": first})  # control: judged, and nothing found
    result = answer(clean, args)
    assert not [f for f in result["findings"] if f["check_id"] == "outcome_zero_missing"]
    assert not [s for s in result["not_applicable"] if s["check_id"] == "outcome_zero_missing"]


def test_the_whipple_index_matches_r_and_finds_only_the_heaped_column():
    index, _ = whipple(TABLE["heaped"].to_numpy(dtype=float))
    assert index == pytest.approx(REFERENCE["whipple_heaped"], abs=1e-6)
    plain, _ = whipple(TABLE["plain"].to_numpy(dtype=float))
    assert plain == pytest.approx(REFERENCE["whipple_plain"], abs=1e-6)
    assert set(hits("rounding")) == {"heaped"}


def test_a_rare_class_matches_r_and_a_small_count_is_hidden():
    [rare] = list(hits("rare_event").values())
    assert rare["columns"] == ["event"]
    assert rare["statistic"]["value"] == pytest.approx(REFERENCE["event_share"], abs=1e-6)
    frame = pd.DataFrame({"flag": ["yes"] * 3 + ["no"] * 197})
    hidden = hits("rare_event", frame, call(numeric=[]))["flag"]
    assert hidden["counts"]["n_minor"] is None
    assert hidden["statistic"]["value"] == pytest.approx(5 / 200, abs=1e-6)
    assert hits("rare_event", args=call(rare_event_share=0.001)) == {}


@pytest.mark.parametrize(
    ("values", "flagged"),
    [([0] * 500 + [1] * 268, False), ([0] * 500 + [1] * 200 + [2] * 68, True)],
)
def test_an_outcome_of_two_values_has_no_floor_or_ceiling_and_one_of_three_does(values, flagged):
    frame = pd.DataFrame({"y": values})
    args = call(numeric=["y"], outcomes=["y"])
    assert ("y" in hits("floor_ceiling", frame, args)) is flagged


def test_the_answer_passes_the_output_firewall():
    args = call()
    seen = screened_call(TABLE, "screening", args)
    assert seen == screening(TABLE, args)
    assert {f["check_id"] for f in seen["screening"]["findings"]} >= {
        "zero_inflation",
        "floor_ceiling",
        "rounding",
        "rare_event",
        "sparse_levels",
    }


def test_the_share_of_a_small_count_at_an_end_cannot_be_multiplied_back_into_it():
    values = [float(v) for v in range(1, 18)] + [17.0, 17.0]  # 3 of 19 rows at the ceiling
    found = hits("floor_ceiling", pd.DataFrame({"score": values}), call(numeric=["score"]))
    ceiling = found["score"]
    assert ceiling["counts"]["n_at_end"] is None and ceiling["counts"]["n_rows"] == 19
    assert ceiling["statistic"]["value"] == pytest.approx(5 / 19, abs=1e-4)
