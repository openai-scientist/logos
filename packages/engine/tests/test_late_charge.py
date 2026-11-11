"""Live 10-23: a pause cancelled model calls that were still waiting for the provider. The provider
billed them, but their tokens never reached the run's recorded usage. The worker thread charged
the meter of the runner that paused; the resumed run starts a new runner with a new meter."""

import asyncio
import json
import threading

from logos_contract import Phase
from pydantic import BaseModel

from logos_engine import EngineSpec, Finish, Reply, Step, StepResult, ToolCall, Usage, run_call
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import keys


class Word(BaseModel):
    word: str


def _reply(word: str) -> Reply:
    call = ToolCall("c", "finish", json.dumps({"word": word}))
    return Reply(tool_calls=(call,), usage=Usage(30, 7))  # 37 tokens a call


def _spec(run):
    return EngineSpec(
        engine_key="lc",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, run)],
        primary_artifact="out.md",
        output_schemas={"out.md": "lc.out/v1"},
        activity_types=["lc.provider_unavailable"],
    )


async def _call(ctx, key):
    result = await run_call(
        ctx, key, role="stage", system="s", task=key, finish=Finish(Word, lambda o, t: [])
    )
    return result.output.word


async def _until(check):
    pause = Backoff()
    async with asyncio.timeout(5):
        while not check():
            await pause()


async def test_a_call_cancelled_by_a_pause_is_charged_to_the_resumed_run(tmp_path):
    fast_in, slow_in, slow_again = threading.Event(), threading.Event(), threading.Event()
    go_fast, release_slow, finish_again = threading.Event(), threading.Event(), threading.Event()
    slow_calls = []
    slow_done = threading.Event()

    def factory(role, config, usage, *args):
        class Client:
            def complete(self, messages, tools, **kwargs):
                task = messages[1]["content"]
                if task == "fast":
                    fast_in.set()
                    go_fast.wait(5)  # it ends once the pause is asked for
                elif task == "slow":
                    slow_calls.append(1)
                    if len(slow_calls) == 1:  # the call the pause cancels
                        slow_in.set()
                        release_slow.wait(5)
                        slow_done.set()
                    else:  # the resumed step asks again
                        slow_again.set()
                        finish_again.wait(5)
                return _reply(task)

        return Client()

    async def step(ctx):
        fast = asyncio.create_task(_call(ctx, "fast"))
        slow = asyncio.create_task(_call(ctx, "slow"))
        try:
            words = [await fast, await slow]
        except BaseException:
            slow.cancel()  # as a stage does when one of its parallel calls stops the step
            await asyncio.gather(slow, return_exceptions=True)
            raise
        return StepResult(outputs={"out.md": " ".join(words)})

    async with EngineHarness(_spec(step), tmp_path / "runs", client_factory=factory) as h:
        run_id = await h.create("auto")
        await _until(lambda: fast_in.is_set() and slow_in.is_set())
        await h.pause(run_id)
        go_fast.set()
        await h.wait_phase(run_id, "paused")
        assert (await h.resume(run_id, keys())).status_code == 200
        await _until(slow_again.is_set)
        release_slow.set()  # the provider answers the cancelled request now
        await _until(slow_done.is_set)
        await asyncio.sleep(0.2)  # the worker thread charges as it ends
        finish_again.set()
        await h.wait_phase(run_id, "published")
        record = h.manager.get(run_id).store.record
    # fast, the cancelled slow request, and the slow request asked again
    assert record.usage["stage"]["input_tokens"] + record.usage["stage"]["output_tokens"] == 3 * 37
