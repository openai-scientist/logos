"""Model calls are durable: a retry inside one step replays the calls the failed try finished."""

from __future__ import annotations

import pytest

from logos_hypothesis.llm.models import LLMTimeout
from tests.fixtures import FixtureLLM
from tests.support import published

pytestmark = pytest.mark.slow


async def test_a_transient_error_retries_the_stage_and_replays_its_finished_calls(make):
    # problem_decompose asks for the tree, then for the topic evaluation: the error hits the second.
    llm = FixtureLLM(overrides={"topic_evaluation": [LLMTimeout("slow")]})
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    assert llm.count("topic_evaluation") == 2  # the failed call, then its retry
    assert llm.count("problem_decompose") == 1  # the retry replayed the finished call
