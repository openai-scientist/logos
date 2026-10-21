"""A rerun with the same inputs starts from the finished steps of the prior run."""

from __future__ import annotations

import pytest

from logos_hypothesis.steps import ORDER
from tests.conftest import params
from tests.support import published

pytestmark = pytest.mark.slow


async def test_a_copied_store_resumes_without_new_model_calls(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    calls = len(h.llm.calls)
    inputs = {"params": params(), "prior_engine_run_id": first}
    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)
    reused = [e for e in await h.events(second) if e["type"] == "hypothesis.run_reused"]
    assert [e["payload"]["steps"] for e in reused] == [list(ORDER)]
    assert len(h.llm.calls) == calls
    assert [m for m, _ in h.platform.artifacts.values() if m.primary]


async def test_changed_params_start_fresh(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    calls = len(h.llm.calls)
    inputs = {"params": params(topic="Another topic"), "prior_engine_run_id": first}
    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)
    assert not [e for e in await h.events(second) if e["type"] == "hypothesis.run_reused"]
    assert len(h.llm.calls) > calls
