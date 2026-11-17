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


def _pooled(value):
    return im.Pooled(value, 0.01, 50.0, 0.1)


def test_the_tipping_point_is_the_smallest_shift_that_crosses_the_sesoi():
    grid = {0.0: _pooled(0.30), -0.5: _pooled(0.22), 0.5: _pooled(0.38), -1.0: _pooled(0.12)}
    assert im.tipping_point(grid, 0.2) == (-1.0, True)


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
