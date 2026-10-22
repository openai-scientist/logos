"""The settled research case reaches the model: the topic, the case block and the references."""

from __future__ import annotations

import dataclasses

import pytest

from tests.conftest import TOPIC, params, research_case
from tests.fixtures import FixtureLiterature, FixtureLLM
from tests.fixtures.fixture_literature import make_fixture_papers
from tests.support import output_json, published

pytestmark = pytest.mark.slow

GIVEN_DOI = "10.5555/given.1"


def _given():
    return dataclasses.replace(
        make_fixture_papers()[0], doi=GIVEN_DOI, title="Named by the researcher"
    )


async def test_the_case_reaches_the_stage_prompts(make):
    llm = FixtureLLM()
    h = await make(llm=llm, literature=FixtureLiterature(by_doi={GIVEN_DOI: _given()}))
    case = research_case(
        context="A pilot at two universities in 2025",
        constraints=["Use public data only"],
        references=[
            {"citation": "Smith 2020, Sleep and exams", "note": "the key study"},
            {"citation": f"https://doi.org/{GIVEN_DOI}"},
        ],
        clarifications=[{"question": "Which students?", "answer": "First-year undergraduates"}],
        charter={
            "objectives": ["map the evidence"],
            "success_criteria": ["one claim that data can test"],
            "assumptions": ["students are adults"],
        },
    )
    run_id = await h.create("auto", inputs={"params": params(case=case)})
    await published(h, run_id)

    for key in ("topic_init", "search_strategy", "hypothesis_gen", "perspective"):
        user = next(c for c in llm.calls if c.key == key).user
        assert "Research case:\n- Intent (find what explains an outcome): " in user, key
        assert "- Context: A pilot at two universities in 2025" in user, key
        if key != "search_strategy":  # that prompt has no constraints line
            assert "Use public data only" in user, key
    gen = next(c for c in llm.calls if c.key == "hypothesis_gen").user
    assert "- Assumptions the research lead made: students are adults" in gen
    assert "- Success criteria: one claim that data can test" in gen
    assert (
        "(looked up in the literature search): Smith 2020, Sleep and exams (the key study)" in gen
    )
    assert (
        "- Clarification the researcher gave: asked 'Which students?'; "
        "answered 'First-year undergraduates'"
    ) in gen
    assert f"DOI {GIVEN_DOI}" in gen
    # the reference with a DOI was looked up and entered the pool with its mark
    h_lit: FixtureLiterature = h.literature
    assert h_lit.looked_up == [GIVEN_DOI]
    meta = output_json(h, run_id, "search", "s04.search_meta.json")
    # the title-only reference was searched for and no paper has that title
    assert [g["status"] for g in meta["references"]] == ["not_found", "resolved"]


async def test_a_minimal_case_has_only_its_intent_in_the_block(make):
    llm = FixtureLLM()
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    gen = next(c for c in llm.calls if c.key == "hypothesis_gen").user
    assert "Research case:\n- Intent (find what explains an outcome): " in gen
    for label in ("Context:", "Assumptions", "Success criteria", "References the researcher"):
        assert label not in gen
    assert f"Topic: {TOPIC}" in gen
