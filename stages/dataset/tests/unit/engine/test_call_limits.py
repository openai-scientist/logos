"""Every model call of the stage has a time limit of its own, so a gateway that hangs never holds
the stage for longer than that call may take."""

from __future__ import annotations

from logos_dataset import engine


def test_every_call_of_the_stage_that_is_not_the_proposal_has_a_limit_below_the_stage_budget():
    budgets = engine.BUDGETS
    limits = {c.name: c.timeout_s for c in engine.CALLS}
    assert all(limits[n] for n in limits if n != "propose"), limits
    assert all(t <= budgets.call_s for t in limits.values() if t), limits
    assert limits["describe"] < limits["draft_map"]


def test_a_description_that_hangs_is_cut_before_the_gateway_gives_up_in_120_seconds():
    assert {c.name: c.timeout_s for c in engine.CALLS}["describe"] < 120


def test_a_batch_that_a_busy_gateway_answers_in_seventy_seconds_is_not_cut():
    """Six side by side description calls on a live gateway took from 44 to more than 60 seconds;
    a limit of one minute cut almost every batch and left the dictionary without meanings."""
    assert {c.name: c.timeout_s for c in engine.CALLS}["describe"] > 70


def test_a_wide_survey_is_described_in_one_round_of_batches_that_fit_the_limit():
    """A batch of 40 columns took 51 seconds and more than 60 on a live gateway, so most batches
    were cut; 30 columns answer in about 40 seconds, and the 172 columns of a wide survey still go
    out in one round of side by side calls."""
    settings = engine.DatasetSettings()
    assert settings.describe_batch <= 30
    assert -(-172 // settings.describe_batch) <= settings.describe_parallel
