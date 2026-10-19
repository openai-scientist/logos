"""Read what an engine run left on disk: step outputs, and the stage-numbered view of them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_engine.testing import EngineHarness

from logos_hypothesis.steps import ORDER
from logos_hypothesis.storage.artifacts import ArtifactStore
from logos_hypothesis.workspace import split_file_name


def step_dir(h: EngineHarness, run_id: str, step: str) -> Path:
    return h.runs_root / run_id / "steps" / f"{ORDER.index(step) + 1:02d}-{step}"


def output(h: EngineHarness, run_id: str, step: str, name: str) -> bytes:
    return (step_dir(h, run_id, step) / name).read_bytes()


def output_json(h: EngineHarness, run_id: str, step: str, name: str) -> Any:
    return json.loads(output(h, run_id, step, name))


def stage_files(h: EngineHarness, run_id: str, dest: Path) -> ArtifactStore:
    """The files of every step as ``stage-NN/<path>``, the layout the contract checks read."""
    art = ArtifactStore(dest)
    for step in ORDER:
        for path in sorted(step_dir(h, run_id, step).glob("s[0-9][0-9].*")):
            stage, relpath = split_file_name(path.name)
            art.write_text(stage, relpath, path.read_text(encoding="utf-8"))
    return art


async def published(h: EngineHarness, run_id: str) -> dict[str, Any]:
    state = await h.wait_phase(run_id, "published", timeout=60)
    await h.wait_delivered(run_id)
    return state


def primary(h: EngineHarness) -> tuple[Any, dict[str, Any]]:
    found = [(m, json.loads(c)) for m, c in h.platform.artifacts.values() if m.primary]
    assert len(found) == 1
    return found[0]


async def open_gate(h: EngineHarness, run_id: str, key: str) -> dict[str, Any]:
    """Wait until the engine waits at the gate ``key`` (its id is ``<key>-<n>``)."""
    state = await h.wait_phase(run_id, "awaiting_researcher", timeout=60)
    gate = state["open_gate"]
    assert gate["gate_id"].rsplit("-", 1)[0] == key, gate["gate_id"]
    return gate


async def choose(h: EngineHarness, run_id: str, gate: dict[str, Any], option: str, **fields: Any):
    """Answer a question gate."""
    response = await h.answer(run_id, gate["gate_id"], action="answer", option_id=option, **fields)
    assert response.status_code == 200, response.text
    return response
