"""A plan with its own level is judged and worded at that level, not at 95%."""

from __future__ import annotations

import json

import pytest

from logos_design import fill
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
