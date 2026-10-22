"""The resource scout: its tools, the finish checks and the fallback to the survey chain."""

import asyncio
import json

import httpx
from logos_engine import (
    ProviderRejected,
    Reply,
    TokenBudget,
    ToolCall,
    Trace,
    Usage,
    UsageMeter,
)

from logos_experiment_design.agents.resources.github import GitHubClient
from logos_experiment_design.agents.resources.hf import HFClient
from logos_experiment_design.agents.resources.models import ResourcesDoc
from logos_experiment_design.agents.resources.pypi import PyPIClient
from logos_experiment_design.agents.resources.scout import (
    Ref,
    Scout,
    ScoutAnswer,
    ScoutChoice,
    SearchGitHub,
    SearchHub,
    SearchPyPI,
    _check,
    scout_resources,
)
from logos_experiment_design.agents.resources.step import run_resources
from logos_experiment_design.config import LLMConfig, RunConfig
from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import load_pack
from tests.unit.resources.test_survey_select import _store

README = "# Card\n## Usage\n" + "load_dataset('acme/sst')\n" * 200 + "## Other\nx\n"


def _hub(request):
    path = request.url.path
    if path == "/api/datasets":
        return httpx.Response(
            200, json=[{"id": "acme/sst", "downloads": 5, "likes": 1}, {"id": "bad id!"}]
        )
    if path == "/api/models":
        return httpx.Response(200, json=[{"id": "acme/base"}])
    if path == "/api/datasets/acme/sst":
        card = {"license": "mit", "dataset_info": {"splits": [{"name": "train"}]}}
        return httpx.Response(200, json={"sha": "rev1", "cardData": card})
    if path == "/api/models/acme/base":
        return httpx.Response(200, json={"sha": "rev2", "tags": ["license:apache-2.0"]})
    if path.endswith("/raw/rev1/README.md"):
        return httpx.Response(200, text=README)
    return httpx.Response(404)


def _github(request):
    path = request.url.path
    if path == "/search/repositories":
        item = {
            "full_name": "o/bench",
            "html_url": "https://github.com/o/bench",
            "description": "d" * 500,
            "stargazers_count": 9,
            "license": {"spdx_id": "MIT"},
        }
        return httpx.Response(200, json={"items": [item, {"full_name": "../x"}]})
    if path == "/repos/o/bench":
        body = {"html_url": "https://github.com/o/bench", "license": None, "archived": False}
        return httpx.Response(200, json=body)
    return httpx.Response(404)


def _pypi(request):
    if request.url.path == "/pypi/rank-bm25/json":
        return httpx.Response(
            200, json={"info": {"name": "rank-bm25", "version": "0.2.2", "summary": "BM25"}}
        )
    return httpx.Response(404)


def _scout(hub=_hub, github=_github, pypi=_pypi):
    return Scout(
        HFClient(transport=httpx.MockTransport(hub)),
        GitHubClient(transport=httpx.MockTransport(github)),
        PyPIClient(transport=httpx.MockTransport(pypi)),
    )


def test_search_hub_returns_refs_and_drops_malformed_ids():
    scout = _scout()
    found = scout.search_hub(None, SearchHub(query="sst", kind="datasets"))
    assert found["results"] == [{"ref": "hf:dataset:acme/sst", "downloads": 5, "likes": 1}]
    models = scout.search_hub(None, SearchHub(query="base", kind="models"))
    assert models["results"][0]["ref"] == "hf:model:acme/base"


def test_hub_card_gives_license_splits_revision_and_a_capped_usage_section():
    card = _scout().hub_card(None, Ref(ref="hf:dataset:acme/sst"))
    assert (card["license"], card["splits"], card["revision"]) == ("mit", ["train"], "rev1")
    assert card["usage"].startswith("load_dataset") and len(card["usage"]) <= 1500
    model = _scout().hub_card(None, Ref(ref="hf:model:acme/base"))
    assert model["license"] == "apache-2.0" and model["usage"] is None


def test_tool_errors_are_observations_not_exceptions():
    scout = _scout()
    assert "not found" in scout.hub_card(None, Ref(ref="hf:dataset:acme/none"))["error"]
    assert "ref must be" in scout.hub_card(None, Ref(ref="nonsense"))["error"]
    assert "ref must be" in scout.github_repo(None, Ref(ref="github:../x"))["error"]
    down = _scout(hub=lambda r: httpx.Response(503), github=lambda r: httpx.Response(503))
    assert "unavailable" in down.search_hub(None, SearchHub(query="q", kind="datasets"))["error"]
    assert "unavailable" in down.search_github(None, SearchGitHub(query="q"))["error"]
    assert "no package" in scout.search_pypi(None, SearchPyPI(name="nope"))["error"]
    assert "not a PyPI" in scout.search_pypi(None, SearchPyPI(name="a b"))["error"]


def test_github_and_pypi_tools_keep_the_url_the_api_returned():
    scout = _scout()
    found = scout.search_github(None, SearchGitHub(query="bench"))
    (hit,) = found["results"]
    assert hit["ref"] == "github:o/bench" and hit["license"] == "MIT"
    assert len(hit["description"]) <= 200
    repo = scout.github_repo(None, Ref(ref="github:o/bench"))
    assert repo["license"] is None and repo["archived"] is False
    assert scout.urls["github:o/bench"] == "https://github.com/o/bench"
    assert scout.search_pypi(None, SearchPyPI(name="rank-bm25"))["ref"] == "pypi:rank-bm25"
    no_github = Scout(HFClient(transport=httpx.MockTransport(_hub)), None, None)
    assert [t.name for t in no_github.tools()] == ["search_hub", "hub_card"]


def _checked(candidates, seen, registry=None, limit=3):
    trace = Trace(_seen={"refs": set(seen)})
    return _check(limit, registry or {})(ScoutAnswer(candidates=candidates), trace)


def test_finish_rejects_unknown_ids_bad_kinds_and_over_cap_lists():
    seen = {"hf:dataset:acme/sst", "hf:model:acme/base", "pypi:rank-bm25"}
    ok = [
        ScoutChoice(resource_id="hf:dataset:acme/sst", kind="benchmark"),
        ScoutChoice(resource_id="hf:model:acme/base", kind="baseline"),
    ]
    assert _checked(ok, seen) == []
    invented = ScoutChoice(resource_id="hf:dataset:made/up", kind="dataset")
    assert "not returned by a tool" in _checked([invented], seen)[0]
    wrong = [
        ScoutChoice(resource_id="hf:model:acme/base", kind="dataset"),
        ScoutChoice(resource_id="pypi:rank-bm25", kind="benchmark"),
    ]
    assert len(_checked(wrong, seen)) == 2
    many = [ScoutChoice(resource_id="hf:dataset:acme/sst", kind="dataset")] * 4
    assert "at most 3" in _checked(many, seen)[0]


def test_finish_accepts_a_registry_ref_only_with_the_registry_kind():
    pack = load_pack(Profile(domain="ml"))
    entry = next(e for e in pack.registry if e.name == "SST-2")
    registry = {"registry:benchmark:sst-2": entry}
    good = ScoutChoice(resource_id="registry:benchmark:sst-2", kind=entry.kind)
    assert _checked([good], set(), registry) == []
    assert _checked([good.model_copy(update={"kind": "baseline"})], set(), registry)


class FakeCtx:
    engine_key = "experiment_design"

    def __init__(self):
        self.usage = UsageMeter()
        self.budget = TokenBudget(1_000_000, name="stage")
        self.activities = []

    def emit(self, activity_type, payload, summary=None):
        self.activities.append(activity_type)

    def checkpoint(self):
        pass

    def _blocking(self, call):
        return asyncio.run(call)


def _calls(*calls):
    return Reply(
        tool_calls=tuple(
            ToolCall(id=f"c{i}", name=name, arguments=json.dumps(args))
            for i, (name, args) in enumerate(calls)
        ),
        usage=Usage(4, 2),
    )


class ScriptedLLM:
    """Agent turns come from the script (the last repeats); a structured call gets a plain
    answer so the survey chain can run after a fallback."""

    cfg = LLMConfig(base_url="http://x", model="m")

    def __init__(self, script=(), structured=()):
        self.script, self.n = list(script), 0
        self.structured = list(structured)

    def complete(self, messages, tools, *, metered=True, **kwargs):
        if any(t["function"]["name"] == "finish" for t in tools):
            if not self.script:
                raise ProviderRejected("provider down")
            reply = self.script[min(self.n, len(self.script) - 1)]
            self.n += 1
            return reply
        name, body = self.structured.pop(0)
        return _calls((name, body))


def _scouted(tmp_path, llm, cfg=None):
    store = _store(tmp_path)
    ctx = FakeCtx()
    found = scout_resources(
        ctx,
        store,
        llm,
        cfg or RunConfig(),
        load_pack(Profile(domain="ml")),
        HFClient(transport=httpx.MockTransport(_hub)),
        "brief",
        "## H1: a claim",
        [],
        github=GitHubClient(transport=httpx.MockTransport(_github)),
        limit=3,
    )
    return store, ctx, found


def _kinds(store):
    return [e["kind"] for e in store.events() if e["kind"].startswith("resources.scout.")]


FINISH = {
    "candidates": [
        {"resource_id": "hf:dataset:acme/sst", "kind": "benchmark", "why": "sentiment"},
        {"resource_id": "github:o/bench", "kind": "baseline", "why": "reference code"},
        {"resource_id": "registry:benchmark:sst-2", "kind": "benchmark"},
    ],
    "gaps": ["no second baseline", " "],
    "tasks": ["sentiment"],
}
INVENTED = {"candidates": [{"resource_id": "hf:dataset:invented", "kind": "dataset"}]}


def test_scout_searches_reads_a_card_and_finishes_with_checked_candidates(tmp_path):
    llm = ScriptedLLM(
        [
            _calls(
                ("search_hub", {"query": "sst", "kind": "datasets"}),
                ("search_github", {"query": "bench"}),
            ),
            _calls(("hub_card", {"ref": "hf:dataset:acme/sst"})),
            _calls(("finish", INVENTED)),
            _calls(("finish", FINISH)),
        ]
    )
    store, ctx, found = _scouted(tmp_path, llm)
    candidates, gaps = found
    by_id = {c.resource_id: c for c in candidates}
    hub = by_id["benchmark:acme-sst"]
    assert (hub.origin, hub.hf_repo_id, hub.name) == ("hf_hub", "acme/sst", "acme/sst")
    repo = by_id["baseline:o-bench"]
    assert repo.origin == "scout" and repo.source_url == "https://github.com/o/bench"
    assert by_id["benchmark:sst-2"].origin == "registry"
    # the registry entries tagged with the tasks come with the finds, as in the survey chain,
    # and an entry the scout named too is not listed twice
    assert [c.origin for c in candidates].count("registry") == len(
        [e for e in load_pack(Profile(domain="ml")).registry if "sentiment" in e.tasks]
    )
    assert len(by_id) == len(candidates)
    assert "benchmark:glue" not in by_id
    assert gaps == ["no second baseline"]
    # one charge per model call, from Reply.usage (4 in, 2 out), four calls
    assert ctx.usage.total == 4 * (4 + 2)
    kinds = _kinds(store)
    assert kinds.count("resources.scout.call") == 5 and kinds.count("resources.scout.choice") == 3
    choices = [e["data"] for e in store.events() if e["kind"] == "resources.scout.choice"]
    assert choices[0]["found_via"] == "search_hub(datasets: 'sst')"
    assert choices[2]["found_via"] == "registry"


def test_scout_that_hits_the_turn_limit_returns_none_and_records_it(tmp_path):
    forever = _calls(("search_hub", {"query": "sst", "kind": "datasets"}))
    store, _, found = _scouted(tmp_path, ScriptedLLM([forever]), RunConfig(task_max_turns=3))
    assert found is None
    (fallback,) = [e["data"] for e in store.events() if e["kind"] == "resources.scout.fallback"]
    assert fallback["stopped"] == "turns"


def test_scout_with_a_failing_provider_returns_none(tmp_path):
    store, _, found = _scouted(tmp_path, ScriptedLLM())
    assert found is None and _kinds(store) == ["resources.scout.fallback"]


def _step(tmp_path, llm, **kw):
    store = _store(tmp_path)
    store.write(2, "research_brief.md", "Brief\n")
    doc = run_resources(
        store,
        llm,
        RunConfig(),
        load_pack(Profile(domain="ml")),
        HFClient(transport=httpx.MockTransport(_hub)),
        **kw,
    )
    return store, doc


SELECT = {
    "choices": [
        {"resource_id": "benchmark:acme-sst", "rank": 1},
        {"resource_id": "baseline:o-bench", "rank": 2},
    ]
}
PLAN = {"queries": [], "tasks": [], "mentions": []}


def test_select_acquire_and_validate_run_unchanged_on_scout_candidates(tmp_path):
    finish = {"candidates": [FINISH["candidates"][0]], "gaps": ["no baseline"]}
    llm = ScriptedLLM(
        [
            _calls(("search_hub", {"query": "sst", "kind": "datasets"})),
            _calls(("finish", finish)),
        ],
        structured=[("submit", SELECT)],
    )
    store, doc = _step(tmp_path, llm, scout_ctx=FakeCtx(), scout_max=3)
    stored = ResourcesDoc.model_validate_json(store.read(3, "resources.json"))
    assert stored == doc
    (picked,) = [r for r in doc.resources if r.resource_id == "benchmark:acme-sst"]
    assert (picked.status, picked.revision, picked.license) == ("verified", "rev1", "mit")
    assert picked.splits == ["train"]
    assert "resource scout: no baseline" in doc.shortfalls
    assert any("baseline" in item and "minimum" in item for item in doc.shortfalls)


def test_a_failed_scout_falls_back_to_the_survey_chain(tmp_path):
    llm = ScriptedLLM(structured=[("submit", PLAN), ("submit", {"choices": []})])
    store, doc = _step(tmp_path, llm, scout_ctx=FakeCtx())
    assert any(e["kind"] == "resources.scout.fallback" for e in store.events())
    assert not any(g.startswith("resource scout") for g in doc.shortfalls)
    assert llm.structured == []  # the plan call and the selection both ran


def test_scout_is_not_used_without_a_scout_context(tmp_path):
    llm = ScriptedLLM(structured=[("submit", PLAN), ("submit", {"choices": []})])
    store, _ = _step(tmp_path, llm)
    assert not any(e["kind"].startswith("resources.scout") for e in store.events())
