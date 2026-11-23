import pytest

from tests.support import world


@pytest.fixture
def fresh(tmp_path):
    """A workspace after the prelude, nothing written by an agent."""
    return world.world(tmp_path)


@pytest.fixture(scope="module")
def planned():
    """Every part of the plan written up to the lock, the split question answered; read it, do
    not change it."""
    ctx, ws = world.filled("lock")
    ctx.reply = ("researcher", "split_anyway", "")
    assert "error" not in world.call(ctx, ws, "choose_split")
    return ctx, ws


@pytest.fixture(scope="module")
def locked():
    ctx, ws = world.filled("lock")
    result = world.lock(ctx, ws)
    assert result.get("ok"), result
    return ctx, ws
