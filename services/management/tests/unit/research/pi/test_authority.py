from types import SimpleNamespace

import pytest

from management.core.engine_settings import PipelineStage
from management.research.pi.authority import (
    authority_for,
    engine_mode,
    escalation_stops,
    review_gate_applies,
)

pytestmark = pytest.mark.unit

STAGE = PipelineStage(stage_key="hypothesis", engine="hypothesis")


def run(mode):
    return SimpleNamespace(interaction_mode=mode)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("charter", ["pi", "researcher"]),
        ("stage_review", ["pi"] * 2),
        ("stage_outcome", ["pi", "researcher"]),
        ("failure", ["pi", "researcher"]),
        ("close", ["pi"] * 2),
    ],
)
def test_matrix(kind, expected):
    modes = ["auto", "light"]
    assert [authority_for(run(mode), kind, STAGE) for mode in modes] == expected


def test_engine_mode_is_the_mode_of_the_run():
    modes = ["auto", "light"]
    assert [engine_mode(run(m)) for m in modes] == modes


@pytest.mark.parametrize(
    ("mode", "gate_kind", "owned"),
    [
        ("auto", "artifact_review", True),
        ("light", "artifact_review", False),
        ("auto", "question", False),
        ("light", "question", False),
    ],
)
def test_review_gate_rule_owns_only_review_gates_in_auto(mode, gate_kind, owned):
    assert review_gate_applies(run(mode), gate_kind) is owned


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
