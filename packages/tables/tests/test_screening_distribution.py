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


def test_a_count_with_extra_zeros_is_found_and_an_overdispersed_count_is_not():
    found = hits("zero_inflation")
    assert set(found) == {"inflated"}
    statistic = found["inflated"]["statistic"]
    assert statistic["value"] == pytest.approx(REFERENCE["inflated_zero_share"], abs=1e-6)


def test_a_column_with_decimals_and_many_zeros_is_zero_inflated():
    rng = np.random.default_rng(4)
    values = rng.gamma(2.0, 3.0, size=500).round(3) + 0.001
    values[:150] = 0.0
    frame = pd.DataFrame({"spend": values})
    assert set(hits("zero_inflation", frame, call(numeric=["spend"]))) == {"spend"}
    # positive control on the threshold: the same column above its share is not reported
    assert hits("zero_inflation", frame, call(numeric=["spend"], zero_share_min=0.5)) == {}


def test_the_shape_of_each_column():
    kinds = {s["column"]: s["kind"] for s in answer()["shapes"]}
    assert kinds == {
        "inflated": "zero_inflated",
        "overdispersed": "count",
        "capped": "continuous",
        "heaped": "continuous",
        "plain": "continuous",
        "likert": "bounded",
    }


def test_a_declared_bound_makes_a_column_bounded_and_a_share_is_bounded():
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"score": rng.normal(50, 5, 300).round(1), "rate": rng.random(300)})
    args = call(numeric=["score", "rate"], bounds={"score": [0, 100]})
    kinds = {s["column"]: s["kind"] for s in answer(frame, args)["shapes"]}
    assert kinds == {"score": "bounded", "rate": "bounded"}


def test_the_ceiling_share_matches_r_and_a_threshold_above_it_reports_nothing():
    found = answer()["findings"]
    [ceiling] = [
        f for f in found if f["check_id"] == "floor_ceiling" and f["columns"] == ["capped"]
    ]
    assert ceiling["statistic"]["name"] == "ceiling_share"
    assert ceiling["statistic"]["value"] == pytest.approx(REFERENCE["ceiling_share"], abs=1e-6)
    above = call(floor_ceiling_share=REFERENCE["ceiling_share"] + 0.01)
    assert "capped" not in hits("floor_ceiling", args=above)


def test_a_scale_of_few_steps_is_not_read_for_floor_or_ceiling():
    assert "likert" not in hits("floor_ceiling")  # about a fifth of the rows at each end
    # positive control: with the floor of levels lowered the same column is reported
    assert "likert" in hits("floor_ceiling", args=call(floor_ceiling_min_levels=3))


def test_a_zero_already_reported_as_inflation_is_not_a_floor_too():
    assert "inflated" in hits("zero_inflation")
    found = [f for f in answer()["findings"] if f["check_id"] == "floor_ceiling"]
    assert not any(
        f["columns"] == ["inflated"] and f["statistic"]["name"] == "floor_share" for f in found
    )


def test_a_declared_bound_outside_the_observed_range_holds_no_rows():
    args = call(bounds={"capped": [-1000.0, 1000.0]})
    assert "capped" not in hits("floor_ceiling", args=args)


def test_the_whipple_index_matches_r_and_finds_only_the_heaped_column():
    index, _ = whipple(TABLE["heaped"].to_numpy(dtype=float))
    assert index == pytest.approx(REFERENCE["whipple_heaped"], abs=1e-6)
    plain, _ = whipple(TABLE["plain"].to_numpy(dtype=float))
    assert plain == pytest.approx(REFERENCE["whipple_plain"], abs=1e-6)
    assert set(hits("rounding")) == {"heaped"}


def test_numbers_rounded_to_a_half_are_on_a_grid_and_free_decimals_are_not():
    rng = np.random.default_rng(8)
    halves = np.round(rng.normal(50, 10, 400) * 2) / 2
    assert whipple(halves)[0] == pytest.approx(5.0)
    assert whipple(rng.normal(50, 10, 400)) is None


def test_large_amounts_with_two_decimals_are_on_a_grid_despite_float_error():
    rng = np.random.default_rng(3)
    amounts = np.round(rng.uniform(131_000, 900_000, 2000), 2)  # cents times 100 miss the integer
    assert whipple(amounts)[0] == pytest.approx(1.0, abs=0.15)
    assert whipple(rng.uniform(131_000, 900_000, 2000)) is None


def test_a_rare_class_matches_r_and_a_small_count_is_hidden():
    [rare] = list(hits("rare_event").values())
    assert rare["columns"] == ["event"]
    assert rare["statistic"]["value"] == pytest.approx(REFERENCE["event_share"], abs=1e-6)
    frame = pd.DataFrame({"flag": ["yes"] * 3 + ["no"] * 197})
    hidden = hits("rare_event", frame, call(numeric=[]))["flag"]
    assert hidden["counts"]["n_minor"] is None
    assert hidden["statistic"]["value"] == pytest.approx(5 / 200, abs=1e-6)
    assert hits("rare_event", args=call(rare_event_share=0.001)) == {}


def test_a_sparse_level_is_counted_and_not_named():
    sparse = hits("sparse_levels")["level"]
    assert sparse["counts"]["n_sparse"] == 1
    assert sparse["counts"]["n_in_sparse"] == REFERENCE["rare_rows"]
    assert sparse["counts"]["n_levels"] == 4
    assert "rare" not in json.dumps(sparse)
    # positive control: below the rows of the rare level it is no longer sparse
    assert hits("sparse_levels", args=call(sparse_level_rows=REFERENCE["rare_rows"])) == {}


def _levels(**sizes: int) -> pd.DataFrame:
    return pd.DataFrame({"level": [name for name, n in sizes.items() for _ in range(n)]})


def test_a_column_most_of_whose_parameters_rest_on_thin_levels_is_sparse():
    table = _levels(a=500, b=500, c=500, d=15, e=15, f=15, g=15)
    found = hits("sparse_levels", table, call(numeric=[]))["level"]
    assert found["counts"]["n_sparse"] == 4
    assert found["counts"]["n_in_sparse"] == 60
    assert found["counts"]["n_levels"] == 7
    # the rule names its limits: at another share of the parameters the column is not reported
    assert hits("sparse_levels", table, call(numeric=[], sparse_level_thin_share=0.7)) == {}
    assert hits("sparse_levels", table, call(numeric=[], sparse_level_thin_rows=15)) == {}


def test_one_thin_level_among_many_rows_costs_a_model_one_parameter_and_is_not_reported():
    table = _levels(a=500, b=500, c=500, d=15)
    assert hits("sparse_levels", table, call(numeric=[])) == {}


def test_even_levels_of_a_small_table_are_not_sparse():
    table = _levels(a=20, b=22, c=19, d=21, e=18)
    assert hits("sparse_levels", table, call(numeric=[])) == {}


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
