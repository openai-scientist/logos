"""Wording guidance reaches the tools and independent critic used by HSW."""

from types import SimpleNamespace
from uuid import uuid4

from management.workspace.question import agent, critic


def test_question_tool_descriptions_carry_wording_guidance_and_constraints():
    context = SimpleNamespace(
        app_state=None, user_id=uuid4(), role="assistant", model="test", workspace_id=uuid4()
    )
    descriptions = {tool.name: tool.fn.__doc__ for tool in agent.question_toolkit(context)}
    for name, target in {
        "question_write_purpose": "20-30 words",
        "question_screen_round": "10-15 words",
        "question_note_paper": "10-15 words",
        "question_add_gap": "one sentence",
        "question_propose": "15-25 words",
        "question_propose_hypothesis_candidates": "exploratory assurance",
        "question_propose_hypothesis": "mathematical thresholds",
        "question_answer_challenge": "resolution reason",
    }.items():
        assert target in descriptions[name]
    assert "researcher's own words" in descriptions["question_write_purpose"]
    assert "checked quote" in descriptions["question_propose_hypothesis"]


def test_critic_runtime_and_tool_receive_wording_guidance():
    assert "10-15 words" in critic.BLIND_INSTRUCTIONS
    assert "one or two sentences per objection" in critic.COMPARE_INSTRUCTIONS
    tools = {t.name: t for t in critic._compare_tools({}, [], [], {}, "test")}
    description = tools["question_critic_object"].fn.__doc__
    assert "one sentence for the recheck" in description
    assert "evidence" in description and "uncertainty" in description
