"""``request_json`` runs through ``logos_engine.run_call``: replay, options, error types."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from logos_engine import MemoryLogStore, ProviderRejected, Reply, Usage

from logos_hypothesis.llm.models import LLMResponseError, LLMTimeout
from logos_hypothesis.pipeline.models import StageContext, Step
from logos_hypothesis.prompts import PromptLoader
from logos_hypothesis.prompts.loader import RenderedPrompt
from logos_hypothesis.science.base import request_json
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.storage.artifacts import ArtifactStore
from tests.fixtures import FixtureLiterature
from tests.fixtures.standalone import standalone_call

PROMPT = RenderedPrompt(system="sys", user="go", json_mode=True, temperature=0.3, max_tokens=99)


class Model:
    """Answers ``{"n": <call number>}``, or raises the given error."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def complete(self, messages, tools, **options: Any) -> Reply:
        self.calls.append(([dict(m) for m in messages], options))
        if self.error is not None:
            raise self.error
        return Reply(content=f'{{"n": {len(self.calls)}}}', usage=Usage(1, 1), finish_reason="stop")


def ctx_for(tmp_path: Path, llm: Model, logs: MemoryLogStore | None = None) -> StageContext:
    return StageContext(
        run_id="r", attempt=1, stage=Step.TOPIC_INIT, topic="t", domains=(), constraints=(),
        settings=HypothesisSettings(stage_max_retries=1), llm=llm,
        literature=FixtureLiterature(), prompts=PromptLoader("ml"),
        artifacts=ArtifactStore(tmp_path / "run"), call=standalone_call(llm, logs),
    )  # fmt: skip


async def test_a_rerun_over_the_same_logs_replays_the_answer_without_a_model_call(tmp_path):
    logs, llm = MemoryLogStore(), Model()
    first = await request_json(ctx_for(tmp_path, llm, logs), PROMPT, label="x")
    again = await request_json(ctx_for(tmp_path, llm, logs), PROMPT, label="x")
    assert first == again == ({"n": 1}, ())
    assert len(llm.calls) == 1


async def test_the_call_carries_the_prompt_and_its_options(tmp_path):
    llm = Model()
    await request_json(ctx_for(tmp_path, llm), PROMPT, label="x", max_tokens=55)
    messages, options = llm.calls[0]
    assert messages == [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    assert options["response_format"] == {"type": "json_object"}
    assert (options["max_tokens"], options["temperature"]) == (55, 0.3)
    plain = RenderedPrompt(system="", user="go", json_mode=False)
    await request_json(ctx_for(tmp_path, llm), plain, label="y")
    assert llm.calls[1][1].get("response_format") is None
    assert "temperature" not in llm.calls[1][1]


async def test_a_provider_rejection_keeps_the_error_type_of_the_old_client(tmp_path):
    llm = Model(ProviderRejected("bad key"))
    with pytest.raises(LLMResponseError, match="bad key") as caught:
        await request_json(ctx_for(tmp_path, llm), PROMPT, label="x")
    assert not caught.value.retryable and isinstance(caught.value.__cause__, ProviderRejected)


async def test_a_retryable_error_reaches_the_caller_unchanged(tmp_path):
    llm = Model(LLMTimeout("slow"))
    with pytest.raises(LLMTimeout):
        await request_json(ctx_for(tmp_path, llm), PROMPT, label="x")
