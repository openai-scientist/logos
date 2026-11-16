"""A stage may choose, from the workspace of the run, the words its repair tasks start from and
whether a confirmed blocking finding goes back to the agent or stays a known risk."""

from dataclasses import replace

from logos_engine.harness import to_engine_spec
from logos_engine.testing import EngineHarness

from .test_repair_before_ask import (
    SCENARIO,
    SELECT,
    Shared,
    _approve_and_publish,
    _gate,
    _spec,
)
from .toy_engine import FINISH, published, tool_reply


async def test_a_stage_that_keeps_findings_as_risks_asks_the_researcher_at_the_first_call(tmp_path):
    spec = replace(_spec([]), keep_findings_as_risks=lambda ws: True)
    llm = Shared(
        [tool_reply(("set_greeting", {"text": "Hello world"}), SELECT), tool_reply(FINISH)]
    )
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=llm) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        # the finding is in the question and the agent was not asked to repair it
        assert SCENARIO in gate["prompt"]
        assert not any("did not refuse" in str(sent[0]) for sent in llm.sent)
        await _approve_and_publish(h, run_id, gate)
        gaps, _ = published(h)
    assert gaps == [f"known risk at greeting.text: {SCENARIO}"]


async def test_a_stage_that_does_not_keep_findings_still_sends_them_back(tmp_path):
    spec = replace(_spec([]), keep_findings_as_risks=lambda ws: False)
    llm = Shared(
        [
            tool_reply(("set_greeting", {"text": "Hello world"}), SELECT),
            tool_reply(("set_greeting", {"text": "Hello there"}), SELECT),
            tool_reply(FINISH),
        ]
    )
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=llm) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        assert any("did not refuse" in str(sent[0]) for sent in llm.sent)
        await _approve_and_publish(h, run_id, gate)


async def test_the_repair_tasks_start_from_the_words_the_stage_chooses_for_the_run(tmp_path):
    spec = replace(
        _spec([]),
        keep_findings_as_risks=lambda ws: True,
        system_prompt_for=lambda ws: "WORKBENCH WORDS OF THIS RUN",
    )
    llm = Shared(
        [tool_reply(("set_greeting", {"text": "Hello world"}), SELECT), tool_reply(FINISH)]
    )
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=llm) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        await _approve_and_publish(h, run_id, gate)
    assert "WORKBENCH WORDS OF THIS RUN" in str(llm.sent[0][0])
    assert spec.system_prompt not in str(llm.sent[0][0])
