"""A run that starts from a dataset brief and its data card."""

from __future__ import annotations

import json

import pytest
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD, DATASET_DATA_SUGGESTIONS

from tests.conftest import TOPIC, params
from tests.fixtures import FixtureLLM
from tests.fixtures.dataset import (
    OBJECTIVE,
    DatasetFiles,
    brief_dict,
    card_dict,
    suggestions_bytes,
)
from tests.support import output_json, primary, published

pytestmark = pytest.mark.slow

CARD_NAMES = {v["name"] for v in card_dict()["variables"]}


def _inputs(h, files: DatasetFiles, *, brief: bool = True, card: bool = True) -> dict:
    refs = []
    if brief:
        refs.append(h.platform.add_input(DATASET_BRIEF, files.brief, "in-brief"))
    if card:
        ref = h.platform.add_input(DATASET_DATA_CARD, files.card, "in-card")
        refs.append({**ref, "primary": False})
    return {"params": params(), "artifacts": refs}


def _with_variables(llm: FixtureLLM):
    exposures = [["remote"], ["tenure"], ["role"]]

    def gen(info):
        data = llm._default_hypothesis_gen(info)
        for h, exposure in zip(data["hypotheses"], exposures, strict=False):
            h["variables"] = {"outcome": ["satisfaction"], "exposure": exposure, "covariates": []}
        return data

    return gen


async def test_a_dataset_run_publishes_hypotheses_that_name_card_variables(make):
    llm = FixtureLLM()
    llm.overrides["hypothesis_gen"] = _with_variables(llm)
    h = await make(llm=llm)
    run_id = await h.create("auto", inputs=_inputs(h, DatasetFiles.make()))
    await published(h, run_id)
    _, doc = primary(h)
    assert doc["hypotheses"]
    for hyp in doc["hypotheses"]:
        names = {*hyp["variables"]["outcome"], *hyp["variables"]["exposure"]}
        assert names and names <= CARD_NAMES
    # the problem of the case is the topic (not the objective of the brief), and the model sees
    # the variables
    topic = next(c for c in llm.calls if c.key == "topic_init")
    assert topic.topic == TOPIC and f"Topic: {TOPIC}" in topic.user
    assert f"Topic: {OBJECTIVE}" not in topic.user and "Chosen question Q1" in topic.user
    gen = next(c for c in llm.calls if c.key == "hypothesis_gen")
    assert "DATASET (the only variables you may use)" in gen.user
    assert "remote — Works remotely" in gen.user and "respondent_id" not in gen.user
    assert '"variables": {"outcome"' in gen.user
    # every prompt that writes a hypothesis, and the reviewer, sees the variables too
    for key in ("perspective", "debate_answer"):
        written = [c for c in llm.calls if c.key == key]
        assert written, key
        assert all("remote — Works remotely" in c.user for c in written), key
        assert all('"variables": {"outcome"' in c.user for c in written), key
    assert "hypotheses must be testable with the variables listed" in gen.user


async def test_a_dataset_run_without_a_brief_runs_on_the_card_and_the_case_problem(make):
    llm = FixtureLLM()
    llm.overrides["hypothesis_gen"] = _with_variables(llm)
    h = await make(llm=llm)
    run_id = await h.create("auto", inputs=_inputs(h, DatasetFiles.make(), brief=False))
    await published(h, run_id)
    _, doc = primary(h)
    assert doc["hypotheses"] and all("falsify" in x for x in doc["hypotheses"])
    topic = next(c for c in llm.calls if c.key == "topic_init")
    assert f"Objective: {TOPIC}" in topic.user and "Chosen question" not in topic.user
    assert "remote — Works remotely" in topic.user


async def test_a_dataset_run_retries_a_set_with_an_unknown_variable(make):
    llm = FixtureLLM()
    good = _with_variables(llm)

    def gen(info):
        data = good(info)
        if info.index == 0:
            data["hypotheses"][0]["variables"]["outcome"] = ["made_up"]
        return data

    llm.overrides["hypothesis_gen"] = gen
    h = await make(llm=llm)
    run_id = await h.create("auto", inputs=_inputs(h, DatasetFiles.make()))
    await published(h, run_id)
    assert llm.count("hypothesis_gen") >= 2
    assert all("made_up" not in str(x["variables"]) for x in primary(h)[1]["hypotheses"])


async def _generated(make, directions: list | None) -> dict:
    llm = FixtureLLM()
    good = _with_variables(llm)

    def gen(info):
        data = good(info)
        if directions is not None:
            data["next_run_directions"] = directions
        return data

    llm.overrides["hypothesis_gen"] = gen
    h = await make(llm=llm)
    files = DatasetFiles.make()
    run_inputs = _inputs(h, files)
    run_inputs["artifacts"].append(
        h.platform.add_input(DATASET_DATA_SUGGESTIONS, suggestions_bytes(), "in-suggestions")
    )
    run_id = await h.create("auto", inputs=run_inputs)
    await published(h, run_id)
    return output_json(h, run_id, "hypothesize", "s08.hypotheses.json")


async def test_generate_keeps_a_valid_direction_with_its_statement_stripped(make):
    direction = {"statement": "  Income shapes satisfaction.  ", "candidate_id": "C1"}
    doc = await _generated(make, [direction])
    assert doc["next_run_directions"] == [
        {
            "statement": "Income shapes satisfaction.",
            "candidate_id": "C1",
            "source_url": "https://dataverse.example.org/dataset.xhtml?id=1",
        }
    ]


async def test_generate_leaves_the_key_out_without_directions(make):
    assert "next_run_directions" not in await _generated(make, None)


async def test_generate_leaves_the_key_out_for_an_empty_list(make):
    assert "next_run_directions" not in await _generated(make, [])


async def test_a_literature_run_has_no_dataset_text(make):
    llm = FixtureLLM()
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    assert all("DATASET" not in c.user for c in llm.calls)
    assert all("variables" not in x for x in primary(h)[1]["hypotheses"])


async def test_a_brief_for_another_card_fails_the_run(make):
    h = await make()
    files = DatasetFiles.make()
    other = DatasetFiles(files.card, json.dumps(brief_dict(b"other card")).encode())
    run_id = await h.create("auto", inputs=_inputs(h, other))
    state = await h.wait_phase(run_id, "failed", timeout=60)
    assert state["failure"]["code"] == "INVALID_PARAMS"
