import copy

import pytest

from tests.support import world


@pytest.fixture
def fresh(tmp_path):
    """A workspace after the prelude, nothing written by an agent."""
    return world.world(tmp_path)


@pytest.fixture(scope="module")
def planned():
    """Every part of the plan written up to the lock; read it, do not change it."""
    return world.filled("lock")


@pytest.fixture(scope="module")
def locked():
    ctx, ws = world.filled("lock")
    result = world.call(ctx, ws, "lock_plan")
    assert result.get("ok"), result
    return ctx, ws


@pytest.fixture
def snapshot():
    return copy.deepcopy(world.snapshot_dict())
