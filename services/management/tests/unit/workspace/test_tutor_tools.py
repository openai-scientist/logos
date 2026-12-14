"""The researcher's tutor is given only tools of its kind that exist and write nothing, and the
blind analysis keeps out the work of every agent but the critic."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_agent.runtime import assistant_work

from management.workspace import kinds, tutor
from management.workspace.context import context_toolkit
from management.workspace.data.agent import agent_toolkit
from management.workspace.data.tools import data_toolkit
from management.workspace.question.agent import question_toolkit
from management.workspace.turns import read_input_tool


def _context(kind: str):
    return SimpleNamespace(
        app_state=None,
        workspace_id=uuid4(),
        study_id=uuid4(),
        kind=kind,
        user_id=uuid4(),
        role="tutor",
        model="m",
        design_id=None,
        session_id=uuid4(),
    )


def _tools(kind: str) -> list:
    context = _context(kind)
    shared = [read_input_tool(context), *context_toolkit(context), tutor.review_tool(context)]
    if kind == "data":
        return [*shared, *data_toolkit(context), *agent_toolkit(context)]
    return [*shared, *question_toolkit(context)]


@pytest.mark.parametrize("kind", ["data", "question"])
def test_every_tool_a_tutor_may_use_exists_and_writes_nothing(kind):
    tools = {t.name: t for t in _tools(kind)}
    allowed = kinds.kind_of(kind).tutor_tools
    assert allowed and allowed <= tools.keys()
    for name in allowed:
        labels = tools[name].labels
        assert not labels.decision and not labels.changes_data, name
        assert tools[name].asks is None, name


def test_only_the_kinds_whose_agent_does_the_work_offer_a_tutor():
    offering = {k.name for k in kinds.registry().values() if k.tutor_tools}
    assert offering == {"data", "question"}


@pytest.mark.parametrize("role", ["assistant", "tutor", "guide", "demo"])
def test_the_blind_analysis_keeps_out_every_agent_but_the_critic(role):
    assert assistant_work({"items": [{"role": role, "text": "x"}]})
    assert not assistant_work({"items": [{"role": "critic"}, {"role": "outcome"}]})
    assert not assistant_work({"role": {"name": "outcome"}})


def test_every_tool_a_question_phase_names_is_given_to_the_assistant():
    from logos_question.phases import TOOLS

    from management.workspace import final_review

    # the assistant's tools: its kind's, and the review's that every Run adds (turns.py)
    given = {t.name for t in [*_tools("question"), *final_review.toolkit(_context("question"))]}
    named = {name for names in TOOLS.values() for name in names}
    assert named - given == set()
