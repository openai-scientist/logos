"""What the way to the lock reads of the methods written for one study."""

from types import SimpleNamespace

import pytest

from logos_design.model import OwnMethod
from logos_design.own import rehearsed

CODE = "def estimate(rows, y, group, adjust_for):\n    return 0.0, 1.0, None\n"


def _plan(status, *, beside):
    way = OwnMethod(
        id="hc3", kind="estimator", label="Straight lines", learns=False, code=CODE,
        why="Another shape of the columns held equal.", beside=beside,
    )  # fmt: skip
    return SimpleNamespace(
        matrix=[], decisions=SimpleNamespace(own_methods=[way]),
        dry_run=status and SimpleNamespace(status=status),
    )  # fmt: skip


@pytest.mark.parametrize("beside", [False, True])
def test_an_estimator_that_passed_its_rehearsal_does_not_hold_the_plan(beside):
    """Live, a way run beside the main one kept two plans from the lock after a rehearsal that
    passed, until the agent dropped the check."""
    assert rehearsed(_plan("passed", beside=beside)) is True
    assert rehearsed(_plan("failed", beside=beside)) is False
    assert rehearsed(_plan(None, beside=beside)) is False
