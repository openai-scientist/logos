"""The imputation sensitivity analysis against R ``mice`` and by its own properties.

The delta shift and Rubin's pooling are checked exactly: the fixture holds five tables completed by
``mice``, and R fitted and pooled them, so the same arithmetic on the same tables must agree to
rounding. The imputation itself is checked against ``mice`` with 200 imputations on a seeded table:
two implementations of chained equations draw different imputations, so their pooled estimates
differ by Monte Carlo error. The tolerance on the estimate is three Monte Carlo standard errors of
the difference of two means of 200 imputations, ``3 * sqrt(2 * B / 200)`` with ``B`` the
between-imputation variance of the R run; the total variance may differ by 10%."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_tables import imputation as im
from logos_tables.ops import impute_sensitivity

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "imputation_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "imputation_data.csv")
COMPLETED = pd.read_csv(FIXTURES / "imputation_completed.csv")
SD = float(DATA["y"].dropna().std(ddof=1))
M = 200


def test_the_generator_hash_is_the_fixture_s():
    import hashlib

    digest = hashlib.sha256((FIXTURES / "imputation_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest
    assert REFERENCE["provenance"]["mice_version"] == "3.19.0"


def test_the_sd_of_the_observed_outcome_is_the_reference_one():
    assert pytest.approx(REFERENCE["sd_observed"], rel=1e-12) == SD


@pytest.mark.parametrize("case", REFERENCE["exact"], ids=lambda c: f"delta={c['delta']}")
def test_the_delta_shift_and_rubin_pooling_equal_mice_on_the_same_completed_tables(case):
    fits = []
    for i in range(1, 6):
        table = COMPLETED[COMPLETED[".imp"] == i].copy()
        table.loc[table["y_missing"], "y"] += case["delta"] * SD
        fits.append(im.fit(table[["y", "e", "x1"]].to_numpy()))
    pooled = im.rubin([f[0] for f in fits], [f[1] for f in fits], fits[0][2])
    assert pooled.value == pytest.approx(case["value"], rel=1e-9, abs=1e-12)
    assert pooled.variance == pytest.approx(case["variance"], rel=1e-9)
    assert pooled.df == pytest.approx(case["df"], rel=1e-9)
    assert pooled.fmi == pytest.approx(case["fmi"], rel=1e-9)


def _first_completed():
    table = COMPLETED[COMPLETED[".imp"] == 1]
    return table[["y", "e", "x1"]].to_numpy(), table["y_missing"].to_numpy(dtype=bool)


def _coefficient(target: np.ndarray, filled: np.ndarray) -> float:
    """The exposure coefficient of ``target`` in least squares on the design of ``filled``."""
    x = np.column_stack([np.ones(len(filled)), filled[:, 1:]])
    return float(np.linalg.lstsq(x, target, rcond=None)[0][1])


def test_a_shift_common_to_both_arms_moves_the_contrast_only_by_their_missing_shares():
    filled, missing = _first_completed()
    base = im.fit(filled)[0]
    moved = im.fit(im.shift_outcome(filled, missing, 1.0))[0]
    # least squares is linear in the outcome: a shift of 1 on the missing rows moves the
    # coefficient by the coefficient of the missing indicator itself
    assert moved - base == pytest.approx(_coefficient(missing.astype(float), filled), abs=1e-12)


def test_a_shift_that_follows_a_two_valued_exposure_moves_only_the_arm_that_is_not_the_reference():
    filled, missing = _first_completed()
    shifted = im.shift_outcome(filled, missing, 1.0, by_exposure=True)
    exposed = filled[:, 1] == 1
    assert np.array_equal(shifted[~(missing & exposed), 0], filled[~(missing & exposed), 0])
    assert np.allclose(shifted[missing & exposed, 0], filled[missing & exposed, 0] + 1.0)
    moved = im.fit(shifted)[0] - im.fit(filled)[0]
    assert moved == pytest.approx(_coefficient((missing & exposed).astype(float), filled))
    # the contrast moves by about the share of missing outcomes in that arm, far more than the
    # common shift moves it (the positive control of the test above)
    common = im.fit(im.shift_outcome(filled, missing, 1.0))[0] - im.fit(filled)[0]
    assert abs(moved) > 3 * abs(common)
    assert moved == pytest.approx(missing[exposed].mean(), abs=0.05)


def test_a_shift_that_follows_a_numeric_exposure_moves_the_slope_per_its_standard_deviation():
    filled, missing = _first_completed()
    numeric = filled.copy()
    numeric[:, 1] = filled[:, 2]  # x1 as the exposure, e as the covariate
    numeric[:, 2] = filled[:, 1]
    weights = im.exposure_weights(numeric)
    assert weights.mean() == pytest.approx(0.0, abs=1e-12)
    assert weights.std(ddof=1) == pytest.approx(1.0)
    moved = im.fit(im.shift_outcome(numeric, missing, 1.0, by_exposure=True))[0]
    target = np.where(missing, weights, 0.0)
    assert moved - im.fit(numeric)[0] == pytest.approx(_coefficient(target, numeric))


def test_the_operation_shifts_by_the_exposure_unless_told_otherwise():
    common = impute_sensitivity(DATA, _args(by_exposure=False))["imputed"]
    armed = impute_sensitivity(DATA, _args())["imputed"]
    assert common["grid"][0] == armed["grid"][0]  # the same imputations under missing at random
    assert common["grid"][2]["estimate"] != armed["grid"][2]["estimate"]
    direct = im.sensitivity(DATA, **_options(seed=5, imputations=6, by_exposure=True))
    assert armed["grid"][2]["estimate"]["abs"] == pytest.approx(abs(direct["grid"][1.0].value))


def test_the_complete_case_fit_equals_lm_with_hc3():
    complete = DATA.dropna()[["y", "e", "x1"]].to_numpy()
    value, variance, df = im.fit(complete)
    reference = REFERENCE["complete_case"]
    assert value == pytest.approx(reference["value"], rel=1e-9)
    assert variance == pytest.approx(reference["variance"], rel=1e-9)
    assert df == reference["df"]


@pytest.fixture(scope="module")
def found():
    return im.sensitivity(
        DATA,
        outcome="y",
        exposure="e",
        covariates=["x1"],
        reference_level=None,
        seed=11,
        imputations=M,
        deltas=[delta for delta in REFERENCE["deltas"] if delta],
        sesoi=0.2,
        min_rows=5,
    )


@pytest.mark.parametrize("case", REFERENCE["monte_carlo"], ids=lambda c: f"delta={c['delta']}")
def test_the_pooled_estimate_matches_mice_within_monte_carlo_error(found, case):
    pooled = found["grid"][float(case["delta"])]
    tolerance = 3 * math.sqrt(2 * case["between"] / case["m"])
    assert case["m"] == M
    assert abs(pooled.value - case["value"]) < tolerance
    assert pooled.variance == pytest.approx(case["variance"], rel=0.10)


def test_the_shift_moves_the_estimate_the_way_mice_does(found):
    values = {delta: found["grid"][float(delta)].value for delta in REFERENCE["deltas"]}
    assert values[-0.5] < values[0] < values[0.5] < values[1]
    reference = {c["delta"]: c["value"] for c in REFERENCE["monte_carlo"]}
    assert reference[-0.5] < reference[0] < reference[0.5] < reference[1]


def _options(**changes):
    options = dict(
        outcome="y",
        exposure="e",
        covariates=["x1"],
        reference_level=None,
        seed=5,
        imputations=8,
        deltas=[-1.0, 1.0],
        sesoi=None,
        min_rows=5,
    )
    return {**options, **changes}


def test_a_seed_gives_the_same_answer_and_another_seed_another():
    first = im.sensitivity(DATA, **_options())
    again = im.sensitivity(DATA, **_options())
    other = im.sensitivity(DATA, **_options(seed=6))
    assert first["grid"] == again["grid"]
    assert first["grid"][0.0].value != other["grid"][0.0].value


def test_a_shift_changes_nothing_when_no_outcome_is_missing():
    whole = DATA.copy()
    whole["y"] = whole["y"].fillna(0.0)
    grid = im.sensitivity(whole, **_options())["grid"]
    assert grid[1.0].value == pytest.approx(grid[0.0].value, rel=1e-12)


def test_a_categorical_exposure_is_coded_against_its_reference_level():
    text = DATA.assign(e=DATA["e"].map({0: "control", 1: "treated"}))
    by_number = im.sensitivity(DATA, **_options())
    by_text = im.sensitivity(text, **_options(reference_level="control"))
    assert by_text["grid"][0.0].value == pytest.approx(by_number["grid"][0.0].value, rel=1e-9)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"exposure": "nope"}, im.UNKNOWN_VARIABLE),
        ({"min_rows": 10_000}, im.TOO_FEW_ROWS),
    ],
)
def test_a_table_that_cannot_be_served_names_a_fixed_reason(change, reason):
    with pytest.raises(im.ImputationError) as caught:
        im.sensitivity(DATA, **_options(**change))
    assert caught.value.reason == reason


def test_a_categorical_column_with_a_missing_cell_cannot_be_imputed():
    table = DATA.assign(group=["a", "b", None] * 100)
    with pytest.raises(im.ImputationError) as caught:
        im.sensitivity(table, **_options(covariates=["x1", "group"]))
    assert caught.value.reason == im.CATEGORICAL_MISSING


def test_an_exposure_without_variation_is_refused():
    table = DATA.assign(e=1.0)
    with pytest.raises(im.ImputationError) as caught:
        im.sensitivity(table, **_options())
    assert caught.value.reason == im.NO_EXPOSURE_VARIATION


def _pooled(value):
    return im.Pooled(value, 0.01, 50.0, 0.1)


def test_the_tipping_point_is_the_smallest_shift_that_crosses_the_sesoi():
    grid = {0.0: _pooled(0.30), -0.5: _pooled(0.22), 0.5: _pooled(0.38), -1.0: _pooled(0.12)}
    assert im.tipping_point(grid, 0.2) == (-1.0, True)


def test_a_grid_that_never_crosses_has_no_tipping_point():
    grid = {0.0: _pooled(0.30), -1.0: _pooled(0.25), 1.0: _pooled(0.35)}
    assert im.tipping_point(grid, 0.2) == (None, True)


def test_a_negative_estimate_is_judged_by_its_size_and_equal_shifts_go_lowest_first():
    grid = {0.0: _pooled(-0.30), -1.0: _pooled(-0.10), 1.0: _pooled(-0.10)}
    assert im.tipping_point(grid, 0.2) == (-1.0, True)


def test_an_estimate_below_the_sesoi_tips_when_a_shift_lifts_it_over():
    grid = {0.0: _pooled(0.10), 0.5: _pooled(0.15), 1.0: _pooled(0.25)}
    assert im.tipping_point(grid, 0.2) == (1.0, False)


def test_without_a_sesoi_there_is_no_tipping_point():
    assert im.tipping_point({0.0: _pooled(0.3)}, None) == (None, None)


# -- the operation ------------------------------------------------------------------------------


def _args(**changes):
    args = {
        "outcome": "y",
        "exposure": "e",
        "covariates": ["x1"],
        "seed": 5,
        "imputations": 6,
        "deltas": [-1.0, 1.0],
        "sesoi": 0.2,
        "min_cell": 5,
    }
    return {**args, **changes}


def _numbers(node):
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, int | float):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _numbers(value)


def test_the_operation_answers_with_no_negative_number_and_signs_apart():
    answer = impute_sensitivity(DATA, _args())["imputed"]
    assert answer["status"] == "pass"
    assert all(n >= 0 and math.isfinite(n) for n in _numbers(answer))
    shifts = [(row["delta"]["abs"], row["delta"]["negative"]) for row in answer["grid"]]
    assert shifts == [(0.0, False), (1.0, True), (1.0, False)]
    low = next(row for row in answer["grid"] if row["delta"]["negative"])
    high = next(
        row for row in answer["grid"] if row["delta"]["abs"] and not row["delta"]["negative"]
    )

    def signed(found):
        return -found["abs"] if found["negative"] else found["abs"]

    # a lower shift of the imputed outcomes gives a lower estimate, whatever the signs
    assert signed(low["estimate"]) < signed(high["estimate"])


def test_the_operation_holds_no_cell_of_the_table_and_the_matcher_finds_one_when_planted():
    answer = impute_sensitivity(DATA, _args())
    cells = {f"{v!r}" for v in DATA["y"].dropna().tolist()}
    text = json.dumps(answer)
    assert not any(cell in text for cell in cells)
    planted = json.dumps({**answer, "leak": float(DATA["y"].dropna().iloc[0])})
    assert any(cell in planted for cell in cells)


def test_the_operation_answers_a_fixed_reason_for_a_table_it_cannot_serve():
    answer = impute_sensitivity(DATA.assign(g=["a", None] * 150), _args(covariates=["g"]))
    assert answer == {"imputed": {"status": "fail", "reason": im.CATEGORICAL_MISSING}}


def test_the_operation_keeps_the_complete_case_estimate_beside_the_pooled_one():
    answer = impute_sensitivity(DATA, _args())["imputed"]
    reference = REFERENCE["complete_case"]["value"]
    assert answer["complete_case"]["estimate"]["abs"] == pytest.approx(abs(reference), rel=1e-9)
    assert "delta" not in answer["complete_case"]


def test_the_tipping_point_is_in_the_answer():
    answer = impute_sensitivity(DATA, _args(deltas=[-2.0, 2.0], sesoi=0.3))["imputed"]
    assert answer["reaches"] in (True, False)
    assert answer["tipping"] is None or set(answer["tipping"]) == {"abs", "negative"}


def test_the_draws_are_numbers_of_the_table_only():
    data = np.array([[1.0, 0.0], [2.0, 1.0], [np.nan, 0.0], [4.0, 1.0], [5.0, 0.0], [6.0, 1.0]])
    filled = im.impute(data, np.random.default_rng(0))
    assert not np.isnan(filled).any()
    assert filled[2, 0] in data[~np.isnan(data[:, 0]), 0]
