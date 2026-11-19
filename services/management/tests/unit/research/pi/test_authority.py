from types import SimpleNamespace

import pytest

from management.research.pi.authority import (
    authority_for,
    escalation_stops,
)

pytestmark = pytest.mark.unit

def run(mode):
    return SimpleNamespace(interaction_mode=mode)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("charter", ["pi", "researcher"]),
        ("stage_outcome", ["pi", "researcher"]),
        ("failure", ["pi", "researcher"]),
        ("close", ["pi"] * 2),
    ],
)
def test_matrix(kind, expected):
    modes = ["auto", "light"]
    assert [authority_for(run(mode), kind) for mode in modes] == expected


@pytest.mark.parametrize(
    ("mode", "code", "stops"),
    [
        ("auto", "integrity", True),
        ("auto", "charter_conflict", True),
        ("auto", "cannot_decide", True),
        ("auto", "low_confidence", False),
        ("auto", "out_of_scope", False),
        ("light", "low_confidence", True),
        ("light", "out_of_scope", True),
    ],
)
def test_escalation(mode, code, stops):
    assert escalation_stops(mode, code) is stops
