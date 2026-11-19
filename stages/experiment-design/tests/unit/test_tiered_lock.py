"""The rehearsal with a scrambled exposure gives no estimate."""

import pytest

from logos_experiment_design import tiered_lock
from logos_experiment_design.workspace import mapping
from tests.support import world


@pytest.fixture
def diagnosed():
    """A plan with every program diagnosed on its twin, nothing locked."""
    return world.filled("covariate_lock")[1]


def locked_once(ws):
    assert isinstance(tiered_lock.lock_covariates(ws), dict)
    return ws


def test_the_rehearsal_runs_the_set_number_of_times_and_gives_no_estimate(diagnosed):
    ws = locked_once(diagnosed)
    found = tiered_lock.rehearse(ws, "H1")
    assert isinstance(found, dict), found
    assert found["permutations"] == 20 and found["ran"] + found["failed"] == 20
    assert found["ran"] > 0
    for key in ("estimate", "value", "ci_low", "ci_high", "p_value", "theta"):
        assert key not in found  # nothing of the relation of the plan leaves it
    assert mapping(ws, tiered_lock.REHEARSALS)["H1"]["permutations"] == 20
