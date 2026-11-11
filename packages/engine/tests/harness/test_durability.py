"""A harness run survives the things a real run meets: the engine restarts while the researcher
is being asked, and while the review runs. Finished work is neither redone nor paid for twice."""

import asyncio
import json
from dataclasses import replace

from logos_engine.harness import to_engine_spec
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
        assert 'toy.select_set {"ids": ["a"]}' in gate["prompt"]  # what is approved is shown
        assert "Why you are asked: this decision is yours" in gate["prompt"]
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


async def test_a_question_names_the_permissions_only_of_a_researcher_who_set_them(tmp_path):
    policy = {"presets": {"toy": "milestones"}, "presence": "present"}
    model = Shared(PINNED_REPLIES)
    async with EngineHarness(to_engine_spec(TOY_WITH_PINNED), tmp_path, client_factory=model) as h:
        gate = await _gate(h, await h.create(mode="light", permission_policy=policy))
        assert "Why you are asked: your permission settings ask before every" in gate["prompt"]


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


async def test_the_run_records_its_decisions_inbox_and_contract(tmp_path):
    model = Shared(PINNED_REPLIES)
    async with EngineHarness(to_engine_spec(TOY_WITH_PINNED), tmp_path, client_factory=model) as h:
        run_id = await h.create(mode="auto")
        await h.wait_phase(run_id, "published")
        store = h.manager.runs[run_id].store
        review_dir = store.step_dir("review")
        decisions = json.loads((review_dir / "decisions.json").read_text())
        inbox = json.loads((review_dir / "inbox.json").read_text())
        contract = json.loads((review_dir / "contract.json").read_text())
    assert [(d["action"], d["outcome"]) for d in decisions] == [
        ("toy.set_greeting", "done"),
        ("toy.select_set", "queued"),
    ]
    assert [i["kind"] for i in inbox] == ["question"] and inbox[0]["id"] == "toy-inbox-1"
    assert contract == [
        {
            "key": "greeting",
            "state": "green",
            "reason": "",
            "spent_tokens": contract[0]["spent_tokens"],
        }
    ]
