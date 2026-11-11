"""The screen divides its level by the procedures tried before, not by their tests."""

import pytest
from logos_contract.artifacts.project import ProjectViews, TriedCount

from logos_execution.data.screen import SCREEN, level_of
from logos_execution.data.subgroups import PROCEDURE, prior_procedures, prior_tests

ROWS = "r" * 64


def _views(*tried: TriedCount) -> ProjectViews:
    return ProjectViews(run_id="now", snapshot_sha256="s", tried=list(tried))


def _tried(procedure: str, count: int, procedures: int, rows: str = ROWS, snapshot: str = "s"):
    return TriedCount(
        snapshot_sha256=snapshot,
        rows=rows,
        procedure=procedure,
        count=count,
        procedures=procedures,
    )


def test_a_screen_of_many_tests_is_one_procedure_and_leaves_the_level_nearly_whole():
    views = _views(_tried(SCREEN, count=200, procedures=1))
    assert prior_tests(views, SCREEN, ROWS) == 200  # as tests, it would switch the screen off
    assert prior_procedures(views, SCREEN, ROWS) == 1
    assert level_of(0.05, prior_procedures(views, SCREEN, ROWS)) == pytest.approx(0.025)


def test_procedures_of_the_hypothesis_scan_the_screen_and_the_subgroup_scan_add_up():
    views = _views(
        _tried(SCREEN, count=46, procedures=2),  # the hypothesis scan and an earlier screen
        _tried(PROCEDURE, count=3, procedures=3),
        _tried(SCREEN, count=9, procedures=9, rows="other"),  # other rows
        _tried(SCREEN, count=9, procedures=9, snapshot="another"),  # another snapshot
    )
    total = prior_procedures(views, PROCEDURE, ROWS) + prior_procedures(views, SCREEN, ROWS)
    assert total == 5


def test_without_views_or_a_snapshot_no_procedure_is_counted():
    assert prior_procedures(None, SCREEN, ROWS) == 0
    assert prior_procedures(ProjectViews(run_id="now"), SCREEN, ROWS) == 0
