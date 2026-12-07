"""One tool round trip with the real model through 9Router. Spends quota: marker ``live``, in no
tier. Reads ``deploy/.env`` (of this checkout, else of the main one) into the process environment
without printing it; LOGOS_STAGE_* stands in for a missing LOGOS_AGENT_*."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    ConfigError,
    MemoryRecord,
    MemorySeal,
    Mode,
    Runtime,
    build_model,
    tool,
)

pytestmark = pytest.mark.live


def _env_files() -> list[Path]:
    here = Path(__file__).resolve().parents[3]
    files = [here / "deploy" / ".env"]
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=here,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if common:
        files.append(Path(common).parent / "deploy" / ".env")
    return files


def _load_env() -> None:
    for path in _env_files():
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                name, sep, value = line.strip().partition("=")
                if sep and name and not name.startswith("#"):
                    os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))
            break
    # deploy/.env names the 9Router endpoint of the stages LOGOS_STAGE_*: the smoke falls back to it
    for part in ("BASE_URL", "API_KEY", "MODEL"):
        if f"LOGOS_STAGE_{part}" in os.environ:
            os.environ.setdefault(f"LOGOS_AGENT_{part}", os.environ[f"LOGOS_STAGE_{part}"])


async def test_one_tool_round_trip_through_9router():
    _load_env()
    try:
        config = AgentConfig.from_env()
    except ConfigError as exc:
        pytest.skip(str(exc))

    @tool(reads_outcome=False, changes_data=False, decision=False)
    def add(a: int, b: int) -> dict:
        """Add two whole numbers."""
        return {"sum": a + b}

    record = MemoryRecord()
    rt = Runtime(
        model=build_model(config),
        tools=[add],
        instructions="Use the add tool for arithmetic. Answer with the number only.",
        record=record,
        seal=MemorySeal(),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
    )
    out = await rt.run("What is 17 + 25?")

    print(f"model: {config.model}")
    assert [e["status"] for e in record.of_type("tool.finished")] == ["ran"]
    assert out.output is not None and "42" in out.output


async def test_the_answer_streams_through_9router():
    _load_env()
    try:
        config = AgentConfig.from_env()
    except ConfigError as exc:
        pytest.skip(str(exc))

    record = MemoryRecord()
    rt = Runtime(
        model=build_model(config),
        tools=[],
        instructions="Answer in two short sentences.",
        record=record,
        seal=MemorySeal(),
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
    )
    began = time.monotonic()
    first_delta = finished = None
    deltas = 0
    async for event in rt.stream("Why do researchers pre-register an analysis plan?"):
        if event["type"] == "message.delta":
            deltas += 1
            first_delta = first_delta or time.monotonic() - began
        if event["type"] == "turn.finished":
            finished = time.monotonic() - began

    print(
        f"model: {config.model}; first delta after {first_delta:.2f}s; "
        f"turn.finished after {finished:.2f}s; {deltas} delta events"
    )
    assert deltas >= 1
    assert record.entries[-1]["status"] == "done"
