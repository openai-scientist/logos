"""The bare agent with a code interpreter: the SDK's ``SandboxAgent`` on the same model
(``LOGOS_AGENT_*``) and the same sandbox image as the platform, Docker with the network off, the
files of one dataset in it. No tool, Skill or guardrail of the platform. Its prompt is frozen and
hashed; it cannot ask, so it gets the simulated researcher's facts as text."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from agents import Agent, RunConfig, Runner
from agents.sandbox import Manifest, SandboxAgent, SandboxRunConfig
from agents.sandbox.capabilities import Shell, ShellToolSet
from agents.sandbox.capabilities.tools import ExecCommandTool
from agents.sandbox.entries import File

from logos_eval.s1 import mapping, person, tables
from logos_eval.s1.key import BenchError
from logos_eval.s1.meter import AdapterError, Meter

IMAGE = "logos-data-sandbox:latest"
IMAGE_ENV = "LOGOS_DATA_SANDBOX_IMAGE"  # the setting the platform reads
SETTINGS = ("LOGOS_AGENT_BASE_URL", "LOGOS_AGENT_API_KEY", "LOGOS_AGENT_MODEL")
TURNS_PER_FILE = 10  # model calls: what one turn of the platform's agent gets, for each file

INSTRUCTIONS = """You are a careful data scientist. You are given the files of one dataset and \
their official documentation, in the working directory of a Linux sandbox with Python, pandas, \
numpy, scipy and scikit-learn, and no network.

Understand and diagnose the data before anyone models it. Read the documentation, then check it \
against the data by running code: what a row is, ids and repeated units, missing values and the \
words or codes that stand for them, duplicates, codes and caps at the ends of ranges, classes and \
their balance, columns that leak the outcome, order in time or space, scales, and differences \
between files that look like versions of one another.

Report only what is true of this data and matters for its use. Every number must come from code \
you ran. Do not report a problem the data does not have.

Answer with one JSON object and nothing else:
{"findings": [{"kind": "<kind>", "file": "<file name as listed>", "columns": ["<column>"], \
"numbers": {"<name>": <value>}}]}
Use a kind of the list below when one fits what you found, with its names of numbers; otherwise \
name your own kind. A kind that is about several files has "file": "". The class distribution is \
reported as outcome_profile on the class column.

Kinds and their numbers:
{vocabulary}
"""


def vocabulary_text() -> str:
    lines = []
    for kind, numbers in mapping.VOCABULARY.items():
        named = "; ".join(f"{name} = {text}" for name, text in numbers.items())
        lines.append(f"- {kind}: {named or 'no number'}")
    return "\n".join(lines)


def instructions() -> str:
    return INSTRUCTIONS.replace("{vocabulary}", vocabulary_text())


def prompt_hash() -> str:
    return mapping.digest([instructions(), TASK])


TASK = """Files of this dataset (the CSV in the sandbox, then the name to report):
{files}

Documentation in the sandbox: {documents}

What the researcher knows, quoted from the documentation:
{facts}"""


def task_text(dataset: str, files: dict[str, Path], documents: dict[str, str]) -> str:
    return TASK.format(
        files="\n".join(f"- {tables.table_name(f)} -> {f}" for f in files),
        documents=", ".join(documents) or "none",
        facts=person.facts(dataset) or "- nothing",
    )


def parse(answer: str, files: dict[str, Path]) -> list[dict[str, Any]]:
    """The findings of the last JSON object of the answer that has them."""
    decoder = json.JSONDecoder()
    found = None
    start = answer.find("{")
    while start >= 0:
        try:
            value, end = decoder.raw_decode(answer, start)
        except ValueError:
            end = start + 1
        else:
            if isinstance(value, dict) and isinstance(value.get("findings"), list):
                found = value["findings"]
        start = answer.find("{", end)
    if found is None:
        raise ValueError("the answer holds no JSON object with findings")
    names = {tables.table_name(f): f for f in files}
    return [
        {
            "kind": str(f["kind"]),
            "file": names.get(str(f.get("file") or ""), str(f.get("file") or "")),
            "columns": [str(c) for c in f.get("columns") or []],
            "numbers": f.get("numbers") if isinstance(f.get("numbers"), dict) else {},
        }
        for f in found
    ]


class _OneShot:
    """No PTY, so each command runs to its end: on Docker for Windows the SDK's PTY path loses
    the output."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def supports_pty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _one_shot(toolset: ShellToolSet) -> None:
    old = toolset.exec_command
    toolset.exec_command = ExecCommandTool(
        session=_OneShot(old.session), user=old.user, workspace_scope=toolset.workspace_scope
    )
    toolset.write_stdin = None


def model_from_environment() -> Any:
    from agents import OpenAIChatCompletionsModel
    from openai import AsyncOpenAI

    if missing := [name for name in SETTINGS if not os.environ.get(name)]:
        raise BenchError(f"set {', '.join(missing)}: the plain agent runs the platform's model")
    base_url, key, model = (os.environ[name] for name in SETTINGS)
    client = AsyncOpenAI(base_url=base_url, api_key=key)
    return OpenAIChatCompletionsModel(model=model, openai_client=client)


def docker_sandbox() -> SandboxRunConfig:
    import docker
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    image = os.environ.get(IMAGE_ENV, IMAGE)
    try:
        engine = docker.from_env()
        engine.images.get(image)
    except Exception as error:
        raise BenchError(f"no Docker sandbox with image {image}: {error}") from error
    return SandboxRunConfig(
        client=DockerSandboxClient(engine),
        options=DockerSandboxClientOptions(image=image, network_mode="none"),
    )


async def _stream(agent: Agent, text: str, config: RunConfig, turns: int, meter: Meter) -> str:
    turn = meter.turn()
    result = Runner.run_streamed(agent, text, run_config=config, max_turns=turns)
    called: dict[str, float] = {}
    try:
        async for event in result.stream_events():
            turn.event()
            if event.type == "raw_response_event":
                if event.data.type == "response.output_text.delta":
                    turn.token()
                continue
            turn.pause()
            if event.type != "run_item_stream_event":
                continue
            raw = getattr(event.item, "raw_item", None)
            call = raw.get("call_id") if isinstance(raw, dict) else getattr(raw, "call_id", None)
            if event.name == "tool_called":
                called[call] = turn.clock()
            elif event.name == "tool_output" and call in called:
                turn.tool("exec_command", turn.clock() - called.pop(call))
        turn.finish()
    finally:
        usage = result.context_wrapper.usage
        meter.usage(
            {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cached_tokens": getattr(usage.input_tokens_details, "cached_tokens", 0),
                "reasoning_tokens": getattr(usage.output_tokens_details, "reasoning_tokens", 0),
            }
        )
    return str(result.final_output)


def run_dataset(
    paths: dict[str, Path],
    model: Any = None,
    sandbox: SandboxRunConfig | None = None,
    meter: Meter | None = None,
) -> dict[str, Any]:
    """The report of the plain agent on one dataset. With a ``model`` given and no ``sandbox``
    the agent has no code to run (a test of what goes in and comes out)."""
    meter = meter or Meter()
    files = {tables.basename(name): path for name, path in paths.items()}
    dataset = mapping.dataset_of(list(files)) or "unknown"
    documents = tables.documents(paths)
    if model is None:
        model, sandbox = model_from_environment(), docker_sandbox()
    meter.models.add(str(getattr(model, "model", type(model).__name__)))
    common = {"name": "plain", "instructions": instructions(), "model": model}
    if sandbox is None:
        agent: Agent = Agent(**common)
    else:
        entries = {
            tables.table_name(f): File(content=tables.csv_bytes(p)) for f, p in files.items()
        }
        entries |= {name: File(content=text.encode()) for name, text in documents.items()}
        agent = SandboxAgent(
            **common,
            default_manifest=Manifest(entries=entries),
            capabilities=[Shell(configure_tools=_one_shot)],
        )
    config = RunConfig(tracing_disabled=True, sandbox=sandbox)
    timeout = float(os.environ.get("BENCH_TURN_TIMEOUT", "1800"))

    async def go() -> str:
        async with asyncio.timeout(timeout):
            return await _stream(
                agent,
                task_text(dataset, files, documents),
                config,
                TURNS_PER_FILE * len(files),
                meter,
            )

    try:
        reported = parse(asyncio.run(go()), files)
    except Exception as error:
        meter.errors += 1
        raise AdapterError(f"{type(error).__name__}: {error}", meter.summary()) from error
    meter.extra["reported"] = reported
    return {
        "findings": mapping.map_findings(reported, list(files)),
        "handoff": {},
        "run": meter.summary(),
    }
