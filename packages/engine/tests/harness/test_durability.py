"""A harness run survives the things a real run meets: the engine restarts while the researcher
is being asked, and while the review runs. Finished work is neither redone nor paid for twice."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from logos_engine.harness import to_engine_spec
from logos_engine.harness.contract import Actor, Workspace
from logos_engine.harness.journal import STATE, HarnessState, Journal
from logos_engine.testing import EngineHarness
from logos_engine.testing.backoff import Backoff
from logos_engine.testing.harness import keys

from .toy_engine import (
    GOOD_REPLIES,
    PINNED_REPLIES,
    TOY_WITH_PINNED,
    TOY_WITH_REVIEW,
    ScriptedLLM,
    published,
)


class Shared(ScriptedLLM):
    """One scripted model for every client, so the count survives an engine restart."""

    def __call__(self, role, config, usage, settings=None):
        return self


async def _gate(h, run_id, previous=None):
    pause = Backoff()
    async with asyncio.timeout(5):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != previous:
                return gate
            await pause()


def _actions(h, name):
    return [e.payload for e in h.platform.of_type("toy.action") if e.payload["action"] == name]


async def test_a_restart_while_asking_reopens_the_same_question_without_new_model_calls(tmp_path):
    model = Shared(PINNED_REPLIES)
    async with EngineHarness(to_engine_spec(TOY_WITH_PINNED), tmp_path, client_factory=model) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        # the action is named by its label; its arguments never reach the researcher as raw JSON
        assert "select set" in gate["prompt"] and '"ids"' not in gate["prompt"]
        assert "permission settings" not in gate["prompt"]  # the researcher never set any
        calls = model.calls

        await h.restart()  # the question stays open; the new process holds no model keys
        again = await _gate(h, run_id)
        assert again["gate_id"] == gate["gate_id"] and model.calls == calls

        await h.answer(run_id, again["gate_id"], action="answer", option_id="approve")
        assert (await h.state(run_id))["phase"] == "paused"
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        assert published(h)[0] == []
        done = [a for a in _actions(h, "toy.select_set") if a["outcome"] == "done"]
        assert len(done) == 1 and done[0]["level"] == "must_ask"
        assert len(_actions(h, "toy.set_greeting")) == 1  # the finished call was not redone
        assert model.calls == calls + 1  # only the turn after the answer


async def test_a_restart_during_review_keeps_the_work_and_its_cost(tmp_path):
    release = asyncio.Event()
    review = TOY_WITH_REVIEW.reviewers[0]

    async def slow_review(ctx, obj):
        await release.wait()
        return await review.review(ctx, obj)

    spec = replace(TOY_WITH_REVIEW, reviewers=[replace(review, review=slow_review)])
    model = Shared(GOOD_REPLIES)
    async with EngineHarness(to_engine_spec(spec), tmp_path, client_factory=model) as h:
        run_id = await h.create(mode="auto")
        pause = Backoff()
        async with asyncio.timeout(5):
            while (await h.state(run_id))["phase"] != "reviewing":
                await pause()
        calls = model.calls

        await h.restart()
        release.set()
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        gaps, body = published(h)
        assert gaps == [] and body == {"greeting": "Hello again"}
        assert model.calls == calls  # the work step was not run again


class _FileHost:
    """A host that keeps each saved state in a file, as a step directory does."""

    engine_key = "toy"

    def __init__(self, root: Path):
        self.root = root

    def write(self, name: str, value: Any) -> None:
        pass

    def save_agent_state(self, agent: str, state: dict[str, Any]) -> None:
        (self.root / f"{agent}.json").write_text(json.dumps(state), encoding="utf-8")

    def load_step_state(self, name: str) -> dict[str, Any] | None:
        try:
            return json.loads((self.root / f"{name}.json").read_text(encoding="utf-8"))
        except OSError:
            return None


def test_a_reopened_journal_has_the_versions_of_its_last_save_and_reads_the_old_format(tmp_path):
    host = _FileHost(tmp_path)
    journal = Journal.open(host)
    ws = Workspace(host, journal)
    for n in range(3):
        ws.put("plan", {"n": n}, Actor.code)
    ws.put("note", "first", Actor.code)
    held = {name: ws.versions(name) for name in ws.names()}
    saved = json.loads((tmp_path / f"{STATE}.json").read_text(encoding="utf-8"))
    assert "versions" not in saved  # the saved state does not grow with the history

    # a put after the last save: its file exists but the saved state does not count it
    journal.record_version("plan", {"n": 99})
    again = Journal.open(host)
    assert {n: again.state.versions[n] for n in again.state.versions} == held

    # a state saved with its versions inline still loads, and keeps them across the next save
    inline = HarnessState(versions=held).model_dump(mode="json")
    (tmp_path / f"{STATE}.json").write_text(json.dumps(inline), encoding="utf-8")
    old = Journal.open(host)
    Workspace(host, old).put("plan", {"n": 3}, Actor.code)
    reopened = Journal.open(host)
    assert reopened.state.versions["plan"] == [*held["plan"], {"n": 3}]
    assert reopened.state.versions["note"] == held["note"]
