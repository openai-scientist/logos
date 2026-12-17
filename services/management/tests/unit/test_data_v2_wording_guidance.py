"""The model receives wording guidance without changing the evidence contract."""

import inspect

from management.workspace.data import agent, critic, tools


def test_agent_field_descriptions_keep_evidence_fields():
    meaning = agent.MeaningItem.model_json_schema()
    finding = agent.FindingItem.model_json_schema()
    assert "5-12 English words" in meaning["properties"]["meaning"]["description"]
    assert {"column", "meaning", "role"} <= set(meaning["required"])
    assert "3-8 English words" in finding["properties"]["name"]["description"]
    assert {"name", "kind", "columns", "evidence", "reason"} <= set(finding["required"])


def test_guidance_preserves_evidence_and_scoped_observations():
    assert "2-3 sentences" in agent.ASK_DESCRIPTION
    assert "up to 3 observations" in agent.ASK_DESCRIPTION
    assert "never justify omitting" in agent.ASK_DESCRIPTION
    assert "every cited run is replayed" in critic.COMPARE_INSTRUCTIONS
    assert "up to 2 English sentences" in critic.COMPARE_INSTRUCTIONS
    assert "all evidence" in critic.BLIND_INSTRUCTIONS
    assert "reason in one English sentence" in inspect.getsource(tools.data_toolkit)
