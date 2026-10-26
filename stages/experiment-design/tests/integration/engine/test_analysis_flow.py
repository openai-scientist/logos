"""The data role "analysis" through the real engine: a data card turns the run into a statistical
analysis plan for the uploaded dataset."""

import hashlib
import json

import pytest
from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    EXPERIMENT_DESIGN_RESOURCES,
    HYPOTHESIS_HYPOTHESES,
)
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_DATA_SUGGESTIONS,
    Candidates,
    DataSuggestions,
)
from logos_engine import Reply, ToolCall, Usage

from logos_experiment_design.engine import ENGINE_KEY
from logos_experiment_design.steps import suggest
from tests.integration.engine.conftest import Factory, RoleProvider, workspace
from tests.support.case import PARAMS
from tests.support.data_card import card_body

pytestmark = pytest.mark.slow

ANALYSIS = {
    "type": "analysis",
    "datasets": ["D1"],
    "outcome": ["satisfaction"],
    "exposure": ["group"],
    "reference_level": "office",
    "covariates": ["rank"],
    "role": "primary",
    "family": "mean_difference",
    "rows": "confirmation",
}


class AnalysisProvider(RoleProvider):
    """The all-purpose scripted model; the indexer describes an analysis, not a benchmark."""

    def complete(self, messages, tools, **kwargs):
        response = super().complete(messages, tools, **kwargs)
        call = response.tool_calls[0] if response.tool_calls else None
        if not (call and call.name == "submit" and "experiments" in call.arguments):
            return response
        body = json.loads(call.arguments)
        for experiment in body["experiments"]:
            experiment |= ANALYSIS | {"seeds": None, "compute_budget": None}
        return Reply(
            tool_calls=(ToolCall(id=call.id, name="submit", arguments=json.dumps(body)),),
            usage=Usage(2, 3),
        )


class AnalysisFactory(Factory):
    def __call__(self, role, config, usage, settings=None):
        return AnalysisProvider(role, usage, self.tweak)


def hypotheses() -> bytes:
    return json.dumps(
        {
            "hypotheses": [
                {
                    "id": "H1",
                    "statement": "Remote staff report higher satisfaction than office staff",
                    "variables": {"outcome": ["satisfaction"], "exposure": ["group"]},
                    "prediction": "> 0",
                    "falsify": {"text": "No gain", "zone": [None, 0], "unit": "points"},
                }
            ]
        }
    ).encode()


async def create(h, mode):
    refs = [
        h.platform.add_input(HYPOTHESIS_HYPOTHESES, hypotheses(), "in-1"),
        h.platform.add_input(DATASET_DATA_CARD, json.dumps(card_body()).encode(), "in-2"),
    ]
    return await h.create(mode, stage_key=ENGINE_KEY, inputs={"artifacts": refs, "params": PARAMS})


async def test_auto_publishes_an_analysis_plan_and_an_analysis_index(make):
    h = await make(factory=AnalysisFactory())
    run_id = await create(h, "auto")
    await h.wait_phase(run_id, "published", timeout=60)
    await h.wait_delivered(run_id)
    ws = workspace(h, run_id)
    assert json.loads((ws / "checkpoint.json").read_text())["role"] == "analysis"
    # the data card is a source, so the numbers it holds are sourced numbers
    assert "data_card.md" in (ws / "sources.json").read_text()
    (resources,) = [
        json.loads(c)
        for m, c in h.platform.artifacts.values()
        if m.schema_id == EXPERIMENT_DESIGN_RESOURCES
    ]
    assert [r["resource_id"] for r in resources["resources"]] == ["D1"]
    (index,) = [
        json.loads(c)
        for m, c in h.platform.artifacts.values()
        if m.schema_id == EXPERIMENT_DESIGN_EXPERIMENT_INDEX
    ]
    assert {e["type"] for e in index["experiments"]} == {"analysis"}
    assert index["experiments"][0]["outcome"] == ["satisfaction"]
    ((plan, body),) = [(m, c) for m, c in h.platform.artifacts.values() if m.primary]
    assert plan.schema_id == EXPERIMENT_DESIGN_EXP_PLAN
    # code renders the typed rows into the plan once, and the index hash names the stored bytes
    text = body.decode() if isinstance(body, bytes) else body
    assert text.count("## Analysis specification") == 1 and "mean_difference" in text
    assert index["plan_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    # no research type was inferred, no resource gate opened
    assert "experiment_design.profile.inferred" not in h.platform.types()
    assert "run.gate_opened" not in h.platform.types()


async def test_light_opens_only_the_plan_gate(make):
    h = await make(factory=AnalysisFactory())
    run_id = await create(h, "light")
    import asyncio

    async with asyncio.timeout(60):
        while not (gate := (await h.state(run_id))["open_gate"]):
            await asyncio.sleep(0.01)
    assert gate["step_key"] == "verify" and gate["kind"] == "artifact_review"
    steps = [e.step_key for e in h.platform.of_type("run.step_changed")]
    assert steps == ["understand", "ground", "design", "critique", "verify"]
    assert (await h.answer(run_id, gate["gate_id"], decided_by="u1")).status_code == 200
    await h.wait_phase(run_id, "published", timeout=60)


async def test_the_suggestions_are_published_beside_the_plan_and_never_gate_it(make, monkeypatch):
    searched = []

    def search(ctx, problem, **kwargs):
        searched.append(kwargs)
        brief = {
            "concepts": [{"name": n, "synonyms": ["alt"]} for n in kwargs["concepts"]],
            "queries": ["survey data"],
        }
        return Candidates.model_validate(
            {"purpose": "replication", "brief": brief, "candidates": []}
        )

    monkeypatch.setattr(suggest, "discover", search)
    h = await make(factory=AnalysisFactory(), settings={"suggest": True})
    run_id = await create(h, "auto")
    await h.wait_phase(run_id, "published", timeout=60)
    await h.wait_delivered(run_id)
    published = {m.schema_id: c for m, c in h.platform.artifacts.values()}
    document = DataSuggestions.model_validate_json(published[EXPERIMENT_DESIGN_DATA_SUGGESTIONS])
    assert [view.purpose for view in document.suggestions] == ["replication"]
    assert searched[0]["concepts"] == ["satisfaction", "group"]
    markdown = published["experiment_design.data_suggestions_markdown/v1"]
    assert "# Data suggestions" in (markdown.decode() if isinstance(markdown, bytes) else markdown)
    ((plan, _),) = [(m, c) for m, c in h.platform.artifacts.values() if m.primary]
    assert plan.schema_id == EXPERIMENT_DESIGN_EXP_PLAN
    assert "run.gate_opened" not in h.platform.types()
