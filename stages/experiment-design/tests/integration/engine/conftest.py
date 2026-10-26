import importlib
import json
import re
from collections import Counter

import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_engine import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness

from logos_experiment_design.engine import ENGINE_KEY, build_spec
from tests.support.case import PARAMS
from tests.support.providers import TypeSafeClient
from tests.support.scripted_llm import EndlessProvider

MAJOR = {
    "id": "F1",
    "severity": "MAJOR",
    "issue": "No control arm",
    "consequence": "Confounding",
    "suggestion": "Add a control arm",
    "category": "control",
}


class RoleProvider(EndlessProvider):
    """The all-purpose scripted model; ``tweak(role, body)`` may change a submitted answer."""

    def __init__(self, role, usage, tweak):
        super().__init__(lambda: usage.add(role, 2, 3))
        self.tweak = tweak

    def complete(self, messages, tools, **kwargs):
        response = super().complete(messages, tools, **kwargs)
        task = json.loads(messages[1]["content"])
        match = re.match(r"Role: (\w+)\.", task.get("task", ""))
        call = response.tool_calls[0] if response.tool_calls else None
        if not (match and call and call.name == "submit"):
            return response
        body = self.tweak(match[1], json.loads(call.arguments))
        return Reply(
            tool_calls=(ToolCall(id=call.id, name="submit", arguments=json.dumps(body)),),
            usage=Usage(2, 3),
        )


class Factory:
    """The engine client factory: every role gets a scripted model; submits are counted by role."""

    def __init__(self, tweak=lambda role, body: body):
        self.roles = Counter()
        self._tweak = tweak

    def tweak(self, role, body):
        self.roles[role] += 1
        return self._tweak(role, body)

    def __call__(self, role, config, usage, settings=None):
        return RoleProvider(role, usage, self.tweak)


def hypotheses_document(count=2) -> bytes:
    return json.dumps(
        {
            "hypotheses": [
                {
                    "id": f"H{n}",
                    "statement": f"Statement {n}",
                    "prediction": "> 0",
                    "falsify": {
                        "text": f"Falsified when outcome {n} fails",
                        "zone": [None, 0],
                        "unit": "points",
                    },
                }
                for n in range(1, count + 1)
            ]
        }
    ).encode()


@pytest.fixture
async def make(tmp_path, monkeypatch):
    """A started harness around the real experiment_design spec and the scripted model."""
    # `logos_engine.decide` is also the function, so the module is imported by name
    monkeypatch.setattr(
        importlib.import_module("logos_engine.decide"),
        "_typesafe_client",
        lambda key: TypeSafeClient(),
    )
    started: list[EngineHarness] = []

    async def build(tweak=None, *, max_refinements=2, factory=None, **kwargs) -> EngineHarness:
        factory = factory or (Factory(tweak) if tweak else Factory())
        # The data suggestions search public repositories; only their own test turns them on.
        kwargs.setdefault("settings", {"suggest": False})
        spec = build_spec(tmp_path / "runs", max_refinements=max_refinements)
        harness = EngineHarness(spec, tmp_path / "runs", client_factory=factory, **kwargs)
        harness.factory_roles = factory.roles
        started.append(harness)
        return await harness.start()

    yield build
    for harness in started:
        await harness.stop()


async def create(h: EngineHarness, mode="auto", **overrides) -> str:
    ref = h.platform.add_input(HYPOTHESIS_HYPOTHESES, hypotheses_document())
    body = {
        "stage_key": ENGINE_KEY,
        "inputs": {"artifacts": [ref], "params": PARAMS},
        **overrides,
    }
    return await h.create(mode, **body)


def workspace(h: EngineHarness, run_id: str):
    """The science workspace of a run: its stage folders and journal."""
    return h.runs_root / run_id / "workspace" / run_id


def agent_reads(h: EngineHarness, run_id: str, roles: set[str]) -> set[str]:
    """The documents the agents of ``roles`` read in a run, from their agent logs."""
    read: set[str] = set()
    for path in (h.runs_root / run_id).rglob("agent-*.log.jsonl"):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        key = next(r["key"] for r in records if r["op"] == "invoke_agent")
        if key.split(":")[0] not in roles:
            continue
        for record in records:
            if record["op"] == "tool" and record["tool"] == "read" and record["ok"]:
                args = record["args"]
                read |= set(args["names"]) if "names" in args else {args["name"]}
    return read
