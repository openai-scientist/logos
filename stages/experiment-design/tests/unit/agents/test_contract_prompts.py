import json

import pytest

from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import AgentOutput, WorkflowError
from tests.support.providers import Provider
from tests.support.stores import store_for


def test_question_without_choices_retries_twice_then_stops(tmp_path):
    bad = {"markdown": "Brief", "needs_input": True, "question": "Which population?"}
    provider = Provider([bad, bad, bad])
    store = store_for(tmp_path)
    with pytest.raises(WorkflowError, match="question"):
        run_specialist("framing", store, provider, RunConfig(), {}, [])


def test_question_preserves_explicit_default(tmp_path):
    provider = Provider(
        [
            {
                "markdown": "Brief",
                "needs_input": True,
                "question": "Which population?",
                "options": ["Adults", "Children", "Both"],
                "default": 3,
            }
        ]
    )
    output = run_specialist("framing", store_for(tmp_path), provider, RunConfig(), {}, [])
    assert output.default == 3


def test_missing_revision_response_is_honest_after_two_retries(tmp_path):
    body = {
        "markdown": "Revised",
        "responses": [
            {"finding_id": "F1-1", "outcome": "rebutted", "note": "Source fixes the comparison"}
        ],
    }
    provider = Provider([body, body, body])
    output = run_specialist(
        "revision",
        store_for(tmp_path),
        provider,
        RunConfig(),
        {"revision_findings": json.dumps([{"finding_id": "F1-1"}, {"finding_id": "F1-2"}])},
        [],
    )
    assert [(r.finding_id, r.outcome, r.note) for r in output.responses] == [
        ("F1-1", "rebutted", "Source fixes the comparison"),
        ("F1-2", "not_fixed", "no response from reviser"),
    ]


def test_revision_rebuttal_requires_grounds():
    valid = AgentOutput(
        markdown="Revised",
        responses=[
            {"finding_id": "F1-1", "outcome": "rebutted", "note": "Preserve confirmed intent"}
        ],
    )
    assert valid.responses[0].outcome == "rebutted"
    with pytest.raises(ValueError):
        AgentOutput(markdown="Revised", responses=[{"finding_id": "F1-1", "outcome": "rebutted"}])


def test_wire_revision_mapping_preserves_rebuttal(tmp_path):
    from logos_experiment_design.publication.findings import revision_response

    store = store_for(tmp_path)
    store.write(
        4,
        "revised_plan.json",
        json.dumps(
            {
                "responses": [
                    {
                        "finding_id": "F1-1",
                        "outcome": "rebutted",
                        "note": "Confirmed comparison retained",
                    }
                ]
            }
        ),
    )
    (item,) = revision_response(store)
    assert item.outcome == "rebutted"
    assert item.note == "Confirmed comparison retained"


def test_revision_feedback_names_unknown_and_repeated_finding_ids(tmp_path):
    response = {"finding_id": "F1-1", "outcome": "fixed", "note": "Added"}
    bad = {
        "markdown": "Revised",
        "responses": [response, response, response | {"finding_id": "F1"}],
    }
    good = {"markdown": "Revised", "responses": [response]}
    provider = Provider([bad, good])
    run_specialist(
        "revision",
        store_for(tmp_path),
        provider,
        RunConfig(),
        {"revision_findings": json.dumps([{"finding_id": "F1-1"}])},
        [],
    )
    feedback = json.dumps(provider.inputs[-1], ensure_ascii=False)
    assert "unknown finding_id: F1" in feedback
    assert "repeated finding_id: F1-1" in feedback
