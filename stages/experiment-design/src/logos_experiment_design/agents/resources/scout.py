"""The resource scout: a tool-calling agent that searches the Hub, GitHub and PyPI.

It replaces the survey's query-plan call and fixed query loop (``settings.resource_scout``). The
scout returns refs its tools gave it in this run; code checks every ref and kind, so it cannot
add a resource that no tool returned. The candidates have the shape ``survey`` returns, and
``select`` ranks them unchanged. A stop by limit or error returns None: the caller falls back
to the survey chain (a run ends, it does not stop).
"""

import re
from collections.abc import Callable
from typing import Any, Literal

from logos_engine import (
    AgentLimits,
    Finish,
    OpenAIClient,
    RunContext,
    Tool,
    Trace,
    observe,
    run_agent_blocking,
)
from pydantic import Field

from logos_experiment_design.agents.prompts import prompt
from logos_experiment_design.agents.resources.acquire import (
    _split_names,
    _tag_license,
    _usage_excerpt,
)
from logos_experiment_design.agents.resources.github import GitHubClient, GitHubUnavailable
from logos_experiment_design.agents.resources.hf import HFClient, HFUnavailable
from logos_experiment_design.agents.resources.models import Resource
from logos_experiment_design.agents.resources.pypi import PyPIClient, PyPIUnavailable, parse_package
from logos_experiment_design.agents.resources.survey import (
    evidence_resources,
    hub_repo_id,
    registry_for_tasks,
    registry_resource,
    resource_id,
    supplied_sources,
)
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import Record
from logos_experiment_design.packs import Pack, RegistryEntry
from logos_experiment_design.persistence.store import RunStore

AGENT = "resource_scout"
_HITS = 8  # results per search call
_TEXT = 200  # characters of a description in a result
_USAGE = 1500  # characters of a card's README usage section
_REF_KEY = "refs"
_GITHUB_REPO = re.compile(r"^(?:github:)?([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$")
Kind = Literal["dataset", "benchmark", "baseline", "metric"]
#: The kinds a ref may be given, by where the ref came from.
_KINDS: dict[str, frozenset[str]] = {
    "hf:dataset": frozenset({"dataset", "benchmark"}),
    "hf:model": frozenset({"baseline"}),
    "github": frozenset({"dataset", "benchmark", "baseline", "metric"}),
    "pypi": frozenset({"baseline", "metric"}),
}


class ScoutChoice(Record):
    resource_id: str  # a ref a tool returned: "hf:dataset:o/n", "github:o/n", "registry:..."
    kind: Kind
    why: str = ""


class ScoutAnswer(Record):
    candidates: list[ScoutChoice]
    gaps: list[str] = Field(default_factory=list)
    #: Task keywords for the research, as the survey plan gives them; they pick the registry.
    tasks: list[str] = Field(default_factory=list)


class SearchHub(Record):
    query: str = Field(min_length=1, max_length=200)
    kind: Literal["datasets", "models"]


class Ref(Record):
    ref: str = Field(min_length=1, max_length=200)


class SearchGitHub(Record):
    query: str = Field(min_length=1, max_length=200)


class SearchPyPI(Record):
    name: str = Field(min_length=1, max_length=100)


def _trim(value: Any) -> str | None:
    return value[:_TEXT] if isinstance(value, str) and value else None


def _hub_ref(ref: str) -> tuple[str, str] | None:
    """``(dataset or model, repo id)`` of a Hub ref."""
    kind, _, repo = ref.removeprefix("hf:").partition(":")
    repo_id = hub_repo_id(repo)
    return (kind, repo_id) if kind in ("dataset", "model") and repo_id else None


def _github_ref(ref: str) -> tuple[str, str] | None:
    match = _GITHUB_REPO.match(ref)
    return None if match is None or {".", ".."} & set(match.groups()) else match.groups()


def _card_license(info: dict) -> str | None:
    card = info.get("cardData")
    value = card.get("license") if isinstance(card, dict) else None
    if isinstance(value, list):
        value = ", ".join(x for x in value if isinstance(x, str))
    return value if isinstance(value, str) and value else _tag_license(info)


def _spdx(body: dict) -> str | None:
    value = (body.get("license") or {}).get("spdx_id")
    return value if isinstance(value, str) else None


class Scout:
    """The tools of one scout run. They wrap the read-only clients and never raise."""

    def __init__(self, hf: HFClient, github: GitHubClient | None, pypi: PyPIClient | None):
        self.hf, self.github, self.pypi = hf, github, pypi
        self.urls: dict[str, str] = {}
        self.found_via: dict[str, str] = {}

    def _seen(self, ref: str, how: str, url: str | None = None) -> None:
        # Into the trace too: a resumed or replayed agent restores it from its log (``restore``).
        observe(_REF_KEY, [ref])
        observe(f"{_REF_KEY}.via:{ref}", [how])
        self.found_via.setdefault(ref, how)
        if url:
            observe(f"{_REF_KEY}.url:{ref}", [url])
            self.urls[ref] = url

    def restore(self, trace: Trace) -> None:
        """What the tools of an earlier process saw, from the agent's trace (first call first)."""
        via, url = f"{_REF_KEY}.via:", f"{_REF_KEY}.url:"
        for call in trace.calls:
            for key, values in call.observed.items():
                if key.startswith(via) and values:
                    self.found_via.setdefault(key.removeprefix(via), values[0])
                elif key.startswith(url) and values:
                    self.urls.setdefault(key.removeprefix(url), values[0])

    def search_hub(self, ctx: RunContext, args: SearchHub) -> Any:
        how = f"search_hub({args.kind}: {args.query!r})"
        try:
            search = self.hf.search_datasets if args.kind == "datasets" else self.hf.search_models
            hits = search(args.query, limit=_HITS)
        except HFUnavailable as exc:
            return {"error": f"Hub unavailable: {exc}"}
        prefix = "hf:dataset" if args.kind == "datasets" else "hf:model"
        results = []
        for hit in hits[:_HITS]:
            found = hit.get("id")
            repo_id = hub_repo_id(found if isinstance(found, str) else None)
            if repo_id is None:
                continue
            ref = f"{prefix}:{repo_id}"
            self._seen(ref, how)
            results.append(
                {"ref": ref, "downloads": hit.get("downloads"), "likes": hit.get("likes")}
            )
        return {"results": results}

    def hub_card(self, ctx: RunContext, args: Ref) -> Any:
        parsed = _hub_ref(args.ref)
        if parsed is None:
            return {"error": "ref must be 'hf:dataset:owner/name' or 'hf:model:owner/name'"}
        kind, repo_id = parsed
        is_model = kind == "model"
        try:
            info = self.hf.model_info(repo_id) if is_model else self.hf.dataset_info(repo_id)
            if info is None:
                return {"error": f"Hub repository '{repo_id}' not found"}
            revision = info.get("sha") if isinstance(info.get("sha"), str) else None
            readme = self.hf.readme(repo_id, revision, is_model=is_model) if revision else None
        except HFUnavailable as exc:
            return {"error": f"Hub unavailable: {exc}"}
        ref = f"hf:{kind}:{repo_id}"
        card = info.get("cardData")
        usage = _usage_excerpt(readme) if readme else None
        self._seen(ref, f"hub_card({args.ref})")
        return {
            "ref": ref,
            "license": _card_license(info),
            "splits": _split_names(card if isinstance(card, dict) else {}),
            "revision": revision,
            "usage": usage[:_USAGE] if usage else None,
        }

    def search_github(self, ctx: RunContext, args: SearchGitHub) -> Any:
        if self.github is None:
            return {"error": "GitHub is not available"}
        how = f"search_github({args.query!r})"
        try:
            items = self.github.search_repositories(args.query, limit=_HITS)
        except GitHubUnavailable as exc:
            return {"error": f"GitHub unavailable: {exc}"}
        results = []
        for item in items[:_HITS]:
            name = item.get("full_name")
            if not isinstance(name, str) or _github_ref(name) is None:
                continue
            ref = f"github:{name}"
            url = item.get("html_url")
            self._seen(ref, how, url if isinstance(url, str) else None)
            results.append(
                {
                    "ref": ref,
                    "description": _trim(item.get("description")),
                    "stars": item.get("stargazers_count"),
                    "license": _spdx(item),
                }
            )
        return {"results": results}

    def github_repo(self, ctx: RunContext, args: Ref) -> Any:
        if self.github is None:
            return {"error": "GitHub is not available"}
        parsed = _github_ref(args.ref)
        if parsed is None:
            return {"error": "ref must be 'github:owner/name'"}
        owner, name = parsed
        try:
            repo = self.github.repo(owner, name)
        except GitHubUnavailable as exc:
            return {"error": f"GitHub unavailable: {exc}"}
        if repo is None:
            return {"error": f"GitHub repository '{owner}/{name}' not found"}
        ref = f"github:{owner}/{name}"
        url = repo.get("html_url")
        self._seen(ref, f"github_repo({args.ref})", url if isinstance(url, str) else None)
        return {
            "ref": ref,
            "license": _spdx(repo),
            "description": _trim(repo.get("description")),
            "archived": repo.get("archived"),
        }

    def search_pypi(self, ctx: RunContext, args: SearchPyPI) -> Any:
        if self.pypi is None:
            return {"error": "PyPI is not available"}
        parsed = parse_package(args.name)
        if parsed is None:
            return {"error": "not a PyPI package name"}
        try:
            body = self.pypi.project(parsed[0])
        except PyPIUnavailable as exc:
            return {"error": f"PyPI unavailable: {exc}"}
        info = (body or {}).get("info")
        if not isinstance(info, dict) or not isinstance(info.get("name"), str):
            return {"error": f"PyPI has no package '{parsed[0]}'"}
        ref = f"pypi:{info['name']}"
        self._seen(ref, f"search_pypi({args.name!r})")
        return {"ref": ref, "version": info.get("version"), "summary": _trim(info.get("summary"))}

    def tools(self) -> list[Tool[Any]]:
        tools: list[Tool[Any]] = [
            Tool(
                "search_hub",
                "Search the HuggingFace Hub for datasets or models. Returns refs to read with "
                "hub_card or to finish with.",
                SearchHub,
                self.search_hub,
            ),
            Tool(
                "hub_card",
                "Read a Hub repository by ref: license, splits, revision and the README usage "
                "section.",
                Ref,
                self.hub_card,
            ),
        ]
        if self.github is not None:
            tools += [
                Tool(
                    "search_github",
                    "Search GitHub repositories (benchmark suites, baseline implementations).",
                    SearchGitHub,
                    self.search_github,
                ),
                Tool(
                    "github_repo",
                    "Read a GitHub repository by ref 'github:owner/name': license, description.",
                    Ref,
                    self.github_repo,
                ),
            ]
        if self.pypi is not None:
            tools.append(
                Tool(
                    "search_pypi",
                    "Look up a PyPI package by name (a metric or baseline implementation).",
                    SearchPyPI,
                    self.search_pypi,
                )
            )
        return tools

    def resource(self, choice: ScoutChoice) -> Resource:
        ref, kind = choice.resource_id, choice.kind
        source, _, name = ref.partition(":")
        if source == "hf":
            repo_id = name.partition(":")[2]
            return Resource(
                resource_id=resource_id(kind, repo_id),
                kind=kind,
                name=repo_id,
                origin="hf_hub",
                hf_repo_id=repo_id,
            )
        return Resource(
            resource_id=resource_id(kind, name),
            kind=kind,
            name=name,
            origin="scout",
            source_url=self.urls.get(ref),
            package=name if source == "pypi" else None,
        )


def _check(
    limit: int, registry: dict[str, RegistryEntry]
) -> Callable[[ScoutAnswer, Trace], list[str]]:
    def check(answer: ScoutAnswer, trace: Trace) -> list[str]:
        problems = []
        if len(answer.candidates) > limit:
            problems.append(f"give at most {limit} candidates; you gave {len(answer.candidates)}")
        seen = trace.seen(_REF_KEY)
        for choice in answer.candidates:
            ref = choice.resource_id
            if ref in registry:
                allowed = frozenset({registry[ref].kind})
            elif ref in seen:
                parts = ref.split(":")
                allowed = _KINDS[":".join(parts[:2]) if parts[0] == "hf" else parts[0]]
            else:
                problems.append(f"{ref!r} was not returned by a tool in this run")
                continue
            if choice.kind not in allowed:
                problems.append(f"{ref}: kind must be one of {sorted(allowed)}")
        return problems

    return check


def scout_resources(
    ctx: RunContext,
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    pack: Pack,
    hf: HFClient,
    brief_md: str,
    hypothesis_md: str,
    researcher: list[Resource],
    *,
    github: GitHubClient | None = None,
    pypi: PyPIClient | None = None,
    limit: int = 25,
) -> tuple[list[Resource], list[str]] | None:
    """The candidates and the gaps the scout reports, or None when it stopped without an
    accepted answer (the caller then runs the survey chain)."""
    if cfg.budget.exhausted:
        store.event("resources.scout.fallback", {"stopped": "tokens", "problems": ["no budget"]})
        return None
    registry = {f"registry:{resource_id(e.kind, e.name)}": e for e in pack.registry}
    scout = Scout(hf, github, pypi)
    result = run_agent_blocking(
        ctx,
        AGENT,
        role="stage",
        system=prompt(AGENT),
        task={
            "brief": brief_md,
            "hypotheses": hypothesis_md,
            "sources": supplied_sources(store),
            "profile": store.state.profile.model_dump() if store.state.profile else {},
            "named_in_the_hypothesis_evidence": evidence_resources(hypothesis_md),
            "attached_by_the_researcher": [r.name for r in researcher],
            "minimums": {"benchmark": pack.min_benchmarks, "baseline": pack.min_baselines},
            "registry": [
                {"ref": ref, "name": e.name, "kind": e.kind, "tasks": e.tasks}
                for ref, e in registry.items()
            ],
            "max_candidates": limit,
        },
        tools=scout.tools(),
        finish=Finish(ScoutAnswer, _check(limit, registry)),
        limits=AgentLimits(max_turns=cfg.task_max_turns, max_tokens=cfg.task_max_tokens),
        llm=llm,
        restore=scout.restore,
    )
    # A replayed answer's calls were written when it was given.
    for call in [] if result.metrics.get("replayed") else result.trace.calls:
        store.event(
            "resources.scout.call",
            {
                "turn": call.turn,
                "tool": call.tool,
                "args": call.args,
                "ok": call.ok,
                "result": call.result_summary,
            },
        )
    answer = result.output
    if answer is None:
        store.event(
            "resources.scout.fallback", {"stopped": result.stopped, "problems": result.problems}
        )
        return None
    named = [registry[c.resource_id].name for c in answer.candidates if c.resource_id in registry]
    # As the survey does: the registry entries matching the tasks, then the scout's finds.
    chosen: dict[str, Resource] = {
        found.resource_id: found
        for found in map(registry_resource, registry_for_tasks(pack, answer.tasks, named))
    }
    for choice in answer.candidates:
        entry = registry.get(choice.resource_id)
        found = registry_resource(entry) if entry else scout.resource(choice)
        chosen.setdefault(found.resource_id, found)
        store.event(
            "resources.scout.choice",
            {
                "ref": choice.resource_id,
                "resource_id": found.resource_id,
                "kind": choice.kind,
                "why": choice.why,
                "found_via": "registry" if entry else scout.found_via.get(choice.resource_id),
            },
        )
    gaps = [gap.strip() for gap in answer.gaps if gap.strip()]
    store.event("resources.scout.finished", {"candidates": list(chosen), "gaps": gaps})
    unique: dict[str, Resource] = {}
    for candidate in [*researcher, *chosen.values()]:
        unique.setdefault(candidate.resource_id, candidate)
    return list(unique.values()), gaps
