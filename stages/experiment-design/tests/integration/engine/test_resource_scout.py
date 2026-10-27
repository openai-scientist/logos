"""The resource scout inside a real engine run: a scripted tool-calling model, fake Hub clients."""

import json

import httpx
import pytest
from logos_engine import Reply, ToolCall, Usage

from logos_experiment_design.agents.resources.github import GitHubClient
from logos_experiment_design.agents.resources.hf import HFClient
from logos_experiment_design.agents.resources.pypi import PyPIClient
from logos_experiment_design.steps import ground
from tests.integration.engine.conftest import Factory, RoleProvider, create, workspace

pytestmark = pytest.mark.slow


def _hub(request):
    path = request.url.path
    if path == "/api/datasets":
        return httpx.Response(200, json=[{"id": "acme/sst", "downloads": 5}])
    if path == "/api/datasets/acme/sst":
        card = {"license": "mit", "dataset_info": {"splits": [{"name": "train"}]}}
        return httpx.Response(200, json={"sha": "rev1", "cardData": card})
    return httpx.Response(404)


def _github(request):
    if request.url.path == "/search/repositories":
        item = {"full_name": "o/bench", "html_url": "https://github.com/o/bench"}
        return httpx.Response(200, json={"items": [item]})
    return httpx.Response(404)


@pytest.fixture(autouse=True)
def _offline_clients(monkeypatch):
    monkeypatch.setattr(
        ground, "HFClient", lambda token=None: HFClient(token, httpx.MockTransport(_hub))
    )
    monkeypatch.setattr(
        ground, "GitHubClient", lambda: GitHubClient(transport=httpx.MockTransport(_github))
    )
    monkeypatch.setattr(
        ground, "PyPIClient", lambda: PyPIClient(transport=httpx.MockTransport(_hub))
    )


def _reply(*calls):
    return Reply(
        tool_calls=tuple(
            ToolCall(id=f"call-{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(calls)
        ),
        usage=Usage(5, 3),
    )


GOOD = [
    [("search_hub", {"query": "sst", "kind": "datasets"}), ("search_github", {"query": "bench"})],
    [("hub_card", {"ref": "hf:dataset:acme/sst"})],
    [
        (
            "finish",
            {
                "candidates": [
                    {"resource_id": "hf:dataset:acme/sst", "kind": "benchmark", "why": "sst"},
                    {"resource_id": "github:o/bench", "kind": "baseline", "why": "code"},
                ],
                "gaps": ["only one baseline found"],
            },
        )
    ],
]
INVENTS = [[("finish", {"candidates": [{"resource_id": "hf:dataset:x/y", "kind": "dataset"}]})]]


class ScoutProvider(RoleProvider):
    """The all-purpose scripted model plus an agent script: one entry per assistant turn."""

    def __init__(self, role, usage, tweak, script, used):
        super().__init__(role, usage, tweak)
        self.script, self.used = script, used

    def complete(self, messages, tools, *, metered=True, **kwargs):
        if any(t["function"]["name"] == "finish" for t in tools):
            self.used.append(1)
            turn = sum(m["role"] == "assistant" for m in messages)
            return _reply(*self.script[min(turn, len(self.script) - 1)])
        properties = tools[0]["function"]["parameters"]["properties"]
        if "choices" in properties:  # the selector takes every candidate it is shown
            shown = json.loads(messages[1]["content"])["input"]["candidates"]
            choices = [{"resource_id": c["resource_id"], "rank": n} for n, c in enumerate(shown, 1)]
            return _reply(("submit", {"choices": choices}))
        return super().complete(messages, tools, **kwargs)


class ScoutFactory(Factory):
    def __init__(self, script):
        super().__init__()
        self.script, self.used = script, []

    def __call__(self, role, config, usage, settings=None):
        return ScoutProvider(role, usage, self.tweak, self.script, self.used)


def _journal(ws, kind):
    lines = (ws / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [e["data"] for e in map(json.loads, lines) if e["kind"] == kind]


async def _run(make, script, **settings):
    factory = ScoutFactory(script)
    h = await make(factory=factory, settings=settings)
    run_id = await create(h, "auto")
    await h.wait_phase(run_id, "published", timeout=60)
    ws = workspace(h, run_id)
    return factory, ws, json.loads((ws / "stage-03" / "resources.json").read_text("utf-8"))


async def test_scout_candidates_go_through_select_acquire_and_validate(make):
    factory, ws, doc = await _run(make, GOOD, resource_scout=True)
    by_id = {r["resource_id"]: r for r in doc["resources"]}
    hub = by_id["benchmark:acme-sst"]
    assert (hub["origin"], hub["status"], hub["revision"], hub["license"]) == (
        "hf_hub",
        "verified",
        "rev1",
        "mit",
    )
    assert by_id["baseline:o-bench"]["origin"] == "scout"
    assert "resource scout: only one baseline found" in doc["shortfalls"]
    assert [c["tool"] for c in _journal(ws, "resources.scout.call")] == [
        "search_hub",
        "search_github",
        "hub_card",
        "finish",
    ]
    choices = _journal(ws, "resources.scout.choice")
    assert [c["found_via"] for c in choices] == [
        "search_hub(datasets: 'sst')",
        "search_github('bench')",
    ]
    assert not _journal(ws, "resources.scout.fallback")


async def test_a_scout_that_never_finishes_falls_back_to_the_survey_chain(make):
    factory, ws, doc = await _run(make, INVENTS, resource_scout=True)
    (fallback,) = _journal(ws, "resources.scout.fallback")
    # The same rejected answer three times in a row: stopped long before the turn allowance.
    assert fallback["stopped"] == "no_progress"
    assert len(factory.used) < 12
    assert all(r["origin"] != "scout" for r in doc["resources"])
    assert not any(s.startswith("resource scout") for s in doc["shortfalls"])


async def test_the_scout_is_off_by_default(make):
    factory, ws, doc = await _run(make, GOOD)
    assert factory.used == []
    assert not [e for e in (ws / "events.jsonl").read_text("utf-8").splitlines() if "scout" in e]
