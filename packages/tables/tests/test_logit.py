"""The logistic regression that describes which rows are missing or exposed."""

import numpy as np
import pytest

from logos_tables.screening import logit


def _design(rows: int = 4000, seed: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    design = np.column_stack(
        [rng.normal(size=rows), rng.normal(0, 1000, rows), rng.integers(0, 2, rows).astype(float)]
    )
    chance = 1 / (1 + np.exp(-(0.5 * design[:, 0] + 0.001 * design[:, 1] - design[:, 2])))
    return design, (rng.random(rows) < chance).astype(float)


def _by_least_squares(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The same iterations solved by the singular value decomposition at every step."""
    x = np.column_stack([np.ones(len(y)), design])
    beta = np.zeros(x.shape[1])
    beta[0] = float(np.log(y.mean() / (1 - y.mean())))
    for _ in range(25):
        eta = x @ beta
        chance = 1 / (1 + np.exp(-eta))
        weight = np.clip(chance * (1 - chance), 1e-10, None)
        root = np.sqrt(weight)
        target = eta + (y - chance) / weight
        beta = np.linalg.lstsq(x * root[:, None], root * target, rcond=None)[0]
    return 1 / (1 + np.exp(-(x @ beta)))


def test_the_fitted_chances_are_those_of_the_least_squares_iterations():
    design, y = _design()
    chance, _ = logit.fit(design, y)
    assert chance == pytest.approx(_by_least_squares(design, y), abs=1e-7)


def test_a_design_of_full_rank_needs_no_decomposition_of_the_rows(monkeypatch):
    def refused(*_args, **_kwargs):
        raise AssertionError("the rows were decomposed")

    monkeypatch.setattr(np.linalg, "lstsq", refused)
    design, y = _design()
    chance, _ = logit.fit(design, y)
    assert chance.shape == y.shape


def test_a_repeated_column_keeps_the_fitted_chances_of_the_column_alone():
    design, y = _design()
    repeated = np.column_stack([design, design[:, 0]])
    chance, _ = logit.fit(repeated, y)
    assert chance == pytest.approx(_by_least_squares(design, y), abs=1e-6)
