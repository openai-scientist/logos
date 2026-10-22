"""Through the real runner: a step's plain calls are replayed when the step runs again after a
provider pause, repeats of one call each find their own log, and an in-step retry replays too."""

import json

import pytest
from logos_contract import Phase
from pydantic import BaseModel

from logos_engine import (
    EngineSpec,
    Finish,
    ProviderUnavailable,
    Reply,
    Step,
    StepResult,
    ToolCall,
    Usage,
    run_call,
    runner,
)
from logos_engine.runner import PROVIDER_WAITS
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(runner, "PROVIDER_WAITS", tuple(0 for _ in PROVIDER_WAITS))


class Word(BaseModel):
    word: str


class Script:
    """One model for the whole test: answers in order, raising the exceptions it holds."""

    def __init__(self, items):
        self.items = list(items)
        self.sent: list[str] = []

    def factory(self, role, config, usage, *args):
        script = self

        class Client:
            def complete(self, messages, tools, **kwargs):
                script.sent.append(messages[1]["content"])
                item = script.items.pop(0)
                if isinstance(item, BaseException):
                    raise item
                call = ToolCall("c", "finish", json.dumps({"word": item}))
                return Reply(tool_calls=(call,), usage=Usage(3, 2))

        return Client()


def _spec(run):
    return EngineSpec(
        engine_key="rc",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, run)],
        primary_artifact="out.md",
        output_schemas={"out.md": "rc.out/v1"},
        activity_types=["rc.provider_unavailable", "rc.step_retry"],
    )


async def ask(ctx, task):
    result = await run_call(
        ctx, "word", role="stage", system="s", task=task, finish=Finish(Word, lambda o, t: [])
    )
    return result.output.word


async def test_a_step_rerun_after_a_provider_pause_replays_its_finished_calls(tmp_path):
    script = Script(["a", "b", ProviderUnavailable("503"), "c"])

    async def step(ctx):
        words = [await ask(ctx, "same"), await ask(ctx, "same"), await ask(ctx, "other")]
        return StepResult(outputs={"out.md": " ".join(words)})

    async with EngineHarness(_spec(step), tmp_path / "runs", client_factory=script.factory) as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "paused")
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
    # The two identical calls were made once each; after the pause only the third ran again.
    assert script.sent == ["same", "same", "other", "other"]
    logs = sorted(p.name for p in (tmp_path / "runs").rglob("agent-*.log.jsonl"))
    assert len(logs) == 3 and any("~1" in name for name in logs)


async def test_an_in_step_retry_replays_after_rewinding_the_keys(tmp_path):
    script = Script(["a", "b"])
    tries = []

    async def step(ctx):
        for attempt in range(2):
            ctx.rewind_keys()
            first = await ask(ctx, "one")
            if attempt == 0:
                tries.append(first)
                continue  # as if a later call failed: the step runs its code again
            second = await ask(ctx, "two")
            return StepResult(outputs={"out.md": first + second})
        raise AssertionError

    async with EngineHarness(_spec(step), tmp_path / "runs", client_factory=script.factory) as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
    assert script.sent == ["one", "two"] and tries == ["a"]


async def test_a_rewind_to_a_mark_keeps_the_keys_of_earlier_calls(tmp_path):
    script = Script(["a", "b"])
    seen = []

    async def step(ctx):
        earlier = await ask(ctx, "same")  # an earlier stage of the step
        mark = ctx.key_mark()
        for attempt in range(2):
            ctx.rewind_keys(mark)
            seen.append(await ask(ctx, "same"))  # an identical call of the retried stage
            if attempt == 0:
                continue
            return StepResult(outputs={"out.md": earlier + seen[-1]})
        raise AssertionError

    async with EngineHarness(_spec(step), tmp_path / "runs", client_factory=script.factory) as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
    assert script.sent == ["same", "same"] and seen == ["b", "b"]
