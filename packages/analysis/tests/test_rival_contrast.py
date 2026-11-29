"""The contrast that tells a hypothesis from a rival, on two planted worlds that share a raw
difference of +4: in one the exposure acts (the difference stays +4 after adjusting for the
background factor), in the other the background factor makes it (the difference goes to 0)."""

import math

import numpy as np
import pytest
from scipy import stats

from logos_analysis.rival_contrast import UNRESOLVED, discrimination, problem, reading

N, REPS, NOISE = 100, 1500, 4.0
# the exposure is the sign of the factor plus noise; the factor differs by 2/sqrt(pi) between its
# groups, so the factor alone gives a raw +4 when it carries 4 over that gap
CARRY = 4 / (2 / math.sqrt(math.pi))  # raw +4 when the factor alone makes the difference

ADJUSTED = {
    "quantity": "estimate",
    "rows": "confirmation",
    "hypothesis": {"low": 2.0, "high": None, "expected": 4.0},
    "rival": {"low": -0.5, "high": 0.5, "expected": 0.0},
}


def _world(rng, acts):
    z = rng.normal(size=N)
    x = (z + rng.normal(size=N) > 0).astype(float)
    y = (4.0 * x if acts else CARRY * z) + rng.normal(scale=NOISE, size=N)
    return x, z, y


def _fit(x, z, y, adjust):
    columns = [np.ones(N), x, *([z] if adjust else [])]
    design = np.column_stack(columns)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    se = math.sqrt(resid @ resid / (N - design.shape[1]) * np.linalg.inv(design.T @ design)[1, 1])
    return beta[1], se


def _run(adjust, acts, seed):
    rng = np.random.default_rng(seed)
    fits = [_fit(*_world(rng, acts), adjust) for _ in range(REPS)]
    return np.array(fits)


def test_the_adjusted_contrast_tells_the_worlds_apart_and_the_raw_one_cannot():
    assert problem(ADJUSTED) is None
    acts, confounded = _run(True, True, 1), _run(True, False, 2)
    # the adjusted estimate is the planted +4 in one world and 0 in the other
    assert acts[:, 0].mean() == pytest.approx(4.0, abs=0.1)
    assert confounded[:, 0].mean() == pytest.approx(0.0, abs=0.1)
    se = float(np.concatenate([acts[:, 1], confounded[:, 1]]).mean())
    found = discrimination(ADJUSTED, se)
    # the closed form of the share of a normal estimate in each region
    right_acts = stats.norm.sf(2.0, loc=4.0, scale=se)
    right_confounded = stats.norm.cdf(0.5, scale=se) - stats.norm.cdf(-0.5, scale=se)
    assert found["power"] == pytest.approx((right_acts + right_confounded) / 2, abs=1e-12)
    assert 0.6 < found["power"] < 0.95  # high, and not saturated, at this n
    # the share of the planted estimates that falls in each region is the share the code gives
    in_h = float(np.mean(acts[:, 0] >= 2.0))
    in_r = float(np.mean(np.abs(confounded[:, 0]) <= 0.5))
    assert (in_h + in_r) / 2 == pytest.approx(found["power"], abs=0.03)

    # raw: the exposure gives +4 in both worlds, so it reads the same in both
    raw = {**ADJUSTED, "rival": {**ADJUSTED["rival"], "expected": 4.0}}
    raw_acts, raw_confounded = _run(False, True, 3), _run(False, False, 4)
    assert raw_confounded[:, 0].mean() == pytest.approx(4.0, abs=0.3)
    chance = discrimination(raw, float(raw_acts[:, 1].mean()))
    assert chance["power"] == pytest.approx(0.5, abs=0.02)
    # the honest raw contrast says both worlds give +4: its regions overlap and cannot be locked
    both = {**raw, "rival": {"low": 2.0, "high": None, "expected": 4.0}}
    assert "overlap" in (problem(both) or "")


def test_an_interval_spanning_both_regions_reads_unresolved():
    assert reading(ADJUSTED, 2.4, 5.0) == "hypothesis"
    assert reading(ADJUSTED, -0.3, 0.4) == "rival"
    assert reading(ADJUSTED, -0.3, 2.5) == UNRESOLVED
    assert reading(ADJUSTED, 0.8, 1.6) == UNRESOLVED  # between the regions
