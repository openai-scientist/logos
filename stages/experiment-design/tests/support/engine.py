"""The engine of the stage on the harness: a scripted model for its agent and its reviewer, the
spec over the world, and the inputs and files of a run."""

from __future__ import annotations

import json
from typing import Any

from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness, RepairScript

from logos_experiment_design import engine
from logos_experiment_design.engine import build_spec
from tests.support import world


def turn(*calls: tuple[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return list(calls)


class ScriptedModel:
    """One model for both roles. A task of the agent follows ``script``."""

    max_tokens = 1
    script: dict[str, Any] = {}  # the turns of each contract item a task names

    def __init__(self) -> None:
        self._ids = 0
        self.repair: RepairScript | None = None
        self.seen: list[str] = []
        self.review: dict[str, Any] = {"findings": []}  # the answer of the independent review
        self.reviewed: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.seen.append(json.dumps(messages))
        if "an independent reviewer" in messages[0]["content"]:
            self.reviewed.append(messages[1]["content"])
            answer = json.dumps(self.review)
            if tools:  # a review that may read answers by calling finish
                return Reply(tool_calls=[ToolCall("r", "finish", answer)], usage=Usage(10, 5))
            return Reply(content=answer, usage=Usage(10, 5))
        if self.repair is None:  # read at the first task: a test may replace the script before
            self.repair = RepairScript(self.script)
        return self._reply(*self.repair.turn(messages))

    def _reply(self, *calls: tuple[str, dict[str, Any]]) -> Reply:
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))


def world_spec():
    """The spec of the engine over the world: its prelude clears the default of H3 (see
    ``world.world``)."""
    saved = engine.PRELUDE
    engine.PRELUDE = world.PRELUDE_WITHOUT_H3_DEFAULT
    try:
        return build_spec()
    finally:
        engine.PRELUDE = saved


def create_inputs(
    h: EngineHarness,
    snapshot: dict[str, Any] | None = None,
    hypothesis_set: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = json.dumps(snapshot or world.snapshot_dict()).encode()
    set_body = json.dumps(hypothesis_set or world.set_dict()).encode()
    refs = [
        h.platform.add_input(world.SNAPSHOT_SCHEMA, body, "in-snapshot"),
        h.platform.add_input(world.SET_SCHEMA, set_body, "in-set"),
    ]
    params = {
        "dataset": {
            "original_filename": "so.csv",
            "dataset_version_id": "dv-1",
            "sha256": world.FILE_SHA,
        }
    }
    return {"params": params, "artifacts": refs}


def uploaded(h: EngineHarness) -> dict[str, tuple[Any, bytes]]:
    return {m.filename: (m, c) for m, c in h.platform.artifacts.values()}
