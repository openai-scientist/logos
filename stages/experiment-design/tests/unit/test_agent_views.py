"""An agent reads an object of the workspace only through a view; code reads the stored value."""

from logos_experiment_design.engine import BUDGETS, harness_spec
from logos_experiment_design.workspace import AGENT_VIEWS
from tests.support import world


def test_every_object_a_full_plan_writes_is_readable_or_hidden_from_the_agent():
    spec = harness_spec()
    _, ws = world.filled("lock")
    unreadable = [n for n in ws.names() if n not in spec.agent_views and n not in spec.hidden]
    assert not unreadable, unreadable
    assert spec.views_only


def test_the_answers_of_the_data_host_are_not_readable_by_an_agent():
    spec = harness_spec()
    _, ws = world.filled("lock")
    assert "release_answers" in ws.names() and "release_answers" in spec.hidden
    assert "release_answers" not in AGENT_VIEWS


def test_the_stage_declares_time_limits():
    assert harness_spec().budgets is BUDGETS and BUDGETS.stage_s and BUDGETS.call_s
