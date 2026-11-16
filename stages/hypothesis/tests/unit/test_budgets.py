"""The stage declares its time limits and enforces them: a run of the stage ends in a time known
beforehand, on its best output, and says which limit ended it."""

from __future__ import annotations

from logos_hypothesis import engine
from logos_hypothesis.settings import HypothesisSettings


def test_the_stage_declares_a_limit_for_the_stage_a_call_and_a_task():
    budgets = engine.build_harness().budgets
    assert (budgets.stage_s, budgets.call_s, budgets.task_s) == (1500, 120, 300)
    assert budgets == engine.BUDGETS


def test_a_run_enforces_the_limits_by_default_and_a_setting_can_switch_them_off():
    assert HypothesisSettings().enforce_budgets is True
    assert HypothesisSettings(enforce_budgets=False).enforce_budgets is False  # the control
