"""A run whose units ran while a question waited at the gate, stopped there and resumed, ends with
the same workspace and the same hand-off as the run that never stopped."""

import asyncio
import json
from dataclasses import replace
from typing import Any

from logos_engine.context import Answer, AskOption
from logos_engine.harness import (
    Actor,
    Ask,
    CheckResult,
    ContractItem,
    Question,
    Workspace,
    to_engine_spec,
)
from logos_engine.harness.derive import Derive
from logos_engine.harness.schedule import Unit
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys

from .toy_engine import GOOD_REPLIES, TOY, ScriptedLLM

GOOD = Ask(
    "Outcome",
    "Which column is the outcome?",
    (
        AskOption(id="hours", label="Hours (recommended)", description="The outcome is hours."),
        AskOption(id="salary", label="Salary", description="The outcome is the salary."),
    ),
    "hours",
)


class Shared(ScriptedLLM):
    """One scripted model for every client, so the count survives an engine restart."""

    def __call__(self, role, config, usage, settings=None):
        return self


def _seed(ctx: Any, ws: Workspace) -> None:
    ws.put("seed", {"rows": 3}, Actor.code)


def _choose(ws: Workspace, answer: Answer) -> None:
    ws.put("outcome", {"column": answer.option_id}, Actor.user)


def _loud(ctx: Any, ws: Workspace) -> Any:
    greeting = ws.get("greeting")
    return greeting["text"].upper() if greeting else None


def _handoff(ws: Workspace) -> dict[str, Any]:
    return {name: ws.get(name) for name in ("greeting", "outcome", "loud", "seed")}


SPEC = replace(
    TOY,
    prelude=[Unit("prelude", "seed", _seed, writes=frozenset({"seed"}))],
    contract=[
        *TOY.contract,
        ContractItem(
            "outcome",
            "outcome.column",
            lambda ws: CheckResult(ws.get("outcome") is not None, "no outcome is chosen"),
        ),
    ],
    questions=[Question("outcome", lambda ws: GOOD, _choose, feeds=("outcome",))],
    derives=[Derive("loud", ("greeting",), _loud)],
    build_handoff=_handoff,
)


async def _gate(h, run_id):
    async with asyncio.timeout(5):
        while not (gate := (await h.state(run_id))["open_gate"]):
            await asyncio.sleep(0.01)
    return gate


async def _greeted(h):
    """Wait until the repair of the greeting ended green: it ran while the question waited."""
    async with asyncio.timeout(5):
        while not any(
            e.payload["key"] == "greeting" and e.payload["state"] == "green"
            for e in h.platform.of_type("toy.item")
        ):
            await asyncio.sleep(0.01)


async def _run(tmp_path, stop: bool) -> tuple[Any, dict[str, Any], int]:
    model = Shared(GOOD_REPLIES)
    settings = {"concurrency": 2}
    async with EngineHarness(
        to_engine_spec(SPEC), tmp_path, client_factory=model, settings=settings
    ) as h:
        run_id = await h.create(mode="light")
        gate = await _gate(h, run_id)
        await _greeted(h)
        assert (await h.state(run_id))["open_gate"]["gate_id"] == gate["gate_id"]
        if stop:
            await h.restart()
            gate = await _gate(h, run_id)
        await h.answer(run_id, gate["gate_id"], action="answer", option_id="hours")
        if stop:
            assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        _, content = next(a for a in h.platform.artifacts.values() if a[0].primary)
        snapshot = h.manager.runs[run_id].store.step_dir("work") / "harness.json"
        versions = json.loads(snapshot.read_text())["versions"]
    return json.loads(content), versions, model.calls


async def test_a_resume_at_an_open_gate_with_units_run_beside_it_gives_the_same_result(tmp_path):
    whole = await _run(tmp_path / "whole", stop=False)
    resumed = await _run(tmp_path / "resumed", stop=True)
    assert whole[0] == {
        "greeting": {"text": "Hello world"},
        "outcome": {"column": "hours"},
        "loud": "HELLO WORLD",
        "seed": {"rows": 3},
    }
    assert resumed == whole  # the same hand-off, workspace versions and model calls
