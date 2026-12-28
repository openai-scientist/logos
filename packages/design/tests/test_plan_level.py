"""A plan with its own level is judged and worded at that level, not at 95%."""

from __future__ import annotations

import json

import pytest

from logos_design import check, fill
from logos_design.fill import Aggregates
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)


def _plan(alpha=None):
    counts = Aggregates(n_a=50, n_b=50, sd=1.0)
    return fill(gpa_question(), gpa_data(), gpa_decisions(), aggregates=counts, alpha=alpha)


def test_the_width_a_plan_expects_is_the_one_of_its_level():
    # z * sd * sqrt(1/50 + 1/50): 1.95996 * 0.2 at 95%, 1.64485 * 0.2 at 90%
    assert _plan().protocol.precision.half_width == pytest.approx(0.391993, abs=1e-6)
    made = _plan(0.1).protocol
    assert made.precision.half_width == pytest.approx(0.328971, abs=1e-6)
    # the standard error behind it is the same one
    assert made.diagnosis.se == pytest.approx(_plan().protocol.diagnosis.se)


@pytest.mark.parametrize("predicts", [False, True])
def test_a_plan_names_its_own_level(predicts):
    def text(alpha):
        made = (
            fill(bank_question(question_type="predict"), bank_data(), bank_decisions(arms=[]),
                 alpha=alpha)
            if predicts else _plan(alpha)
        )  # fmt: skip
        return json.dumps(made.protocol.model_dump(mode="json"))

    assert "95% interval" in text(None)
    at_90 = text(0.1)
    assert "90% interval" in at_90 and "95%" not in at_90


def test_a_rehearsal_is_held_to_the_level_of_the_plan():
    seen = {"draws": 200, "missed": 0.1, "half_width": 0.3}
    assert check.too_sure(seen)
    assert not check.too_sure({**seen, "meant": 0.1})
