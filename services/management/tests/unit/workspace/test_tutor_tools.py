"""The researcher's tutor is given only tools of its kind that exist and write nothing, and the
blind analysis keeps out the work of every agent but the critic."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_agent.runtime import assistant_work

from management.workspace import kinds, tutor
from management.workspace.context import search_tool
from management.workspace.data.agent import agent_toolkit
from management.workspace.data.tools import data_toolkit
from management.workspace.design.toolkit import design_toolkit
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
        reading=None,
    )


def _tools(kind: str) -> list:
    context = _context(kind)
    shared = [read_input_tool(context), search_tool(context), tutor.review_tool(context)]
    if kind == "data":
        return [*shared, *data_toolkit(context), *agent_toolkit(context)]
    return [*shared, *(design_toolkit if kind == "design" else question_toolkit)(context)]


@pytest.mark.parametrize("kind", ["data", "question", "design"])
def test_every_tool_a_tutor_may_use_exists_and_writes_nothing(kind):
    tools = {t.name: t for t in _tools(kind)}
    allowed = kinds.kind_of(kind).tutor_tools
    assert allowed and allowed <= tools.keys()
    for name in allowed:
        labels = tools[name].labels
        assert not labels.decision and not labels.changes_data, name
        assert tools[name].asks is None, name


@pytest.mark.parametrize("role", ["assistant", "tutor", "guide", "demo"])
def test_the_blind_analysis_keeps_out_every_agent_but_the_critic(role):
    assert assistant_work({"items": [{"role": role, "text": "x"}]})
    assert not assistant_work({"items": [{"role": "critic"}, {"role": "outcome"}]})
    assert not assistant_work({"role": {"name": "outcome"}})


def test_every_tool_a_question_phase_names_is_given_to_the_assistant():
    from logos_question.phases import TOOLS

    from management.workspace import review as reviews

    # the assistant's tools: its kind's, and the review's that every Run adds (turns.py)
    given = {t.name for t in [*_tools("question"), *reviews.toolkit(_context("question"))]}
    named = {name for names in TOOLS.values() for name in names}
    assert named - given == set()
