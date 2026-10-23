"""Collect candidate resources from the researcher, the registry, sources and the Hub."""

import json
import re
from collections.abc import Mapping
from typing import Any, Literal

from logos_engine import OpenAIClient
from pydantic import Field

from logos_experiment_design.agents.resources.hf import HFClient, HFUnavailable
from logos_experiment_design.agents.resources.models import Resource
from logos_experiment_design.agents.structured import structured_call
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import Record
from logos_experiment_design.packs import Pack, RegistryEntry
from logos_experiment_design.persistence.store import RunStore

_SOURCE_CHARS = 4000
_EVIDENCE_LINE = re.compile(r"^\s+- (?:Data|Metrics): (.+)$", re.MULTILINE)
_DATASET_SOURCE = re.compile(r"(?:^|/)(?:\d+[-_.]?)?dataset-[^/]*\.json$")


class Mention(Record):
    name: str
    kind: Literal["dataset", "benchmark", "baseline", "metric"]
    source_url: str | None = None
    #: The model's guess of the Hub id ("owner/name"). Only a Hub lookup can verify it.
    hf_repo_id: str | None = None
    #: An algorithm baseline with no Hub id: the PyPI package that implements it, as
    #: "name" or "name==version".
    package: str | None = None


class SurveyPlan(Record):
    queries: list[str] = Field(default_factory=list, max_length=5)
    tasks: list[str] = Field(default_factory=list)
    mentions: list[Mention] = Field(default_factory=list)


_REPO_ID = re.compile(r"^[\w.-]+(?:/[\w.-]+)?$")


def hub_repo_id(value: str | None) -> str | None:
    value = (value or "").strip()
    return value if _REPO_ID.match(value) else None


def canonical(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")


_VERSION = re.compile(r"v?\d+(-\d+)*")


def names_entry(mention: str, entry: str) -> bool:
    """A mention names a registry entry by its name, or by its name and a version
    ("Defects4J v2.0" names "Defects4J"; "CIFAR-10-C" does not name "CIFAR-10")."""
    m, e = canonical(mention), canonical(entry)
    return m == e or (m.startswith(e + "-") and _VERSION.fullmatch(m[len(e) + 1 :]) is not None)


def resource_id(kind: str, name: str) -> str:
    return f"{kind}:{canonical(name)}"


def _is_dataset_source(path: str) -> bool:
    return bool(_DATASET_SOURCE.search(path.replace("\\", "/")))


def researcher_resources(sources: Mapping[str, str]) -> list[Resource]:
    """Datasets the researcher attached; each source body is a platform.dataset/v1 descriptor."""
    found = []
    for path, text in sources.items():
        if not _is_dataset_source(path):
            continue
        try:
            body = json.loads(text)
            name = body["original_filename"]
        except (ValueError, KeyError, TypeError):
            continue
        if not isinstance(name, str) or not name:
            continue
        version, sha256 = body.get("version_number"), body.get("sha256")
        found.append(
            Resource(
                resource_id=resource_id("dataset", name),
                kind="dataset",
                name=name,
                origin="researcher",
                revision=str(version) if version is not None else None,
                sha256=sha256 if isinstance(sha256, str) and sha256 else None,
            )
        )
    return found


def evidence_resources(hypothesis_md: str) -> list[str]:
    """Data and metrics lines of the hypothesis evidence; they may name resources to consider."""
    return list(dict.fromkeys(_EVIDENCE_LINE.findall(hypothesis_md)))


def registry_for_tasks(pack: Pack, tasks: list[str], named: list[str]) -> list[RegistryEntry]:
    """The registry entries tagged with one of ``tasks`` or named in ``named``; all of them when
    that leaves none (or no task is given)."""
    wanted = {task.casefold() for task in tasks}
    return [
        entry
        for entry in pack.registry
        if not wanted
        or wanted & {task.casefold() for task in entry.tasks}
        or any(names_entry(name, entry.name) for name in named)
    ] or list(pack.registry)


def supplied_sources(store: RunStore) -> dict[str, str]:
    """The supplied documents (not the dataset descriptors), each cut to a prompt-sized head."""
    return {
        path: text[:_SOURCE_CHARS]
        for path, text in store.sources().items()
        if not _is_dataset_source(path)
    }


def registry_resource(entry: RegistryEntry) -> Resource:
    return Resource(
        resource_id=resource_id(entry.kind, entry.name),
        kind=entry.kind,
        name=entry.name,
        origin="registry",
        source_url=entry.source_url,
        license=entry.license,
        hf_repo_id=entry.hf_repo_id,
    )


def survey(
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    pack: Pack,
    hf: HFClient,
    brief_md: str,
    hypothesis_md: str,
    researcher: list[Resource],
    *,
    ctx: Any = None,
) -> list[Resource]:
    sources = supplied_sources(store)
    plan = structured_call(
        store,
        llm,
        cfg,
        "surveyor",
        {
            "brief": brief_md,
            "hypotheses": hypothesis_md,
            "sources": sources,
            "Resources named in the hypothesis evidence": evidence_resources(hypothesis_md),
        },
        SurveyPlan,
        ctx=ctx,
    )
    visible = "\n".join([brief_md, hypothesis_md, *sources.values()])
    # A curated entry the hypotheses name is kept whatever the tasks: its verifiable source
    # wins over the evidence card's (live: Defects4J was filtered out and stayed unverified).
    named = [mention.name for mention in plan.mentions if mention.name.strip()]
    registry = registry_for_tasks(pack, plan.tasks, named)
    candidates: list[Resource] = list(researcher)
    candidates += [registry_resource(entry) for entry in registry]
    candidates += [
        Resource(
            resource_id=resource_id(mention.kind, mention.name),
            kind=mention.kind,
            name=mention.name,
            origin="evidence_card",
            # A URL is trusted only when it is quoted in the supplied text.
            source_url=mention.source_url
            if mention.source_url and mention.source_url in visible
            else None,
            hf_repo_id=hub_repo_id(mention.hf_repo_id),
            package=mention.package if mention.kind == "baseline" else None,
        )
        for mention in plan.mentions
        if mention.name.strip()
    ]
    for query in plan.queries:
        try:
            hits = hf.search_datasets(query, limit=5)
        except HFUnavailable as exc:
            store.event("benchmark.hub_unavailable", {"query": query, "reason": str(exc)})
            break
        for hit in hits:
            repo_id = hit.get("id")
            if isinstance(repo_id, str) and repo_id:
                candidates.append(
                    Resource(
                        resource_id=resource_id("dataset", repo_id),
                        kind="dataset",
                        name=repo_id,
                        origin="hf_hub",
                        hf_repo_id=repo_id,
                    )
                )
    unique: dict[str, Resource] = {}
    for candidate in candidates:
        unique.setdefault(candidate.resource_id, candidate)
    return list(unique.values())
