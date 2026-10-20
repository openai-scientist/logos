"""What the steps need besides the run context: process settings, test seams and run parameters."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_engine import RunContext, StepError

from logos_hypothesis.literature.models import LiteraturePort, Paper, SearchReport
from logos_hypothesis.literature.search import build_literature
from logos_hypothesis.pipeline.models import Sleep
from logos_hypothesis.prompts.loader import PromptLoader, run_domain
from logos_hypothesis.settings import HypothesisSettings

TOPIC_MIN, TOPIC_MAX, MAX_DOMAINS = 12, 2000, 6
MAX_GUIDANCE_LINES, MAX_GUIDANCE_CHARS = 20, 500
INVALID_PARAMS = "INVALID_PARAMS"

LiteratureFactory = Callable[[RunContext, HypothesisSettings], LiteraturePort]


def literature_from_integrations(ctx: RunContext, settings: HypothesisSettings) -> LiteraturePort:
    """The configured providers; their keys are the run's integrations, never the environment."""
    keys = {name: value.get_secret_value() for name, value in ctx.integrations.items()}
    return build_literature(settings, cache_root=Path(settings.literature_cache_dir), api_keys=keys)


class LazyLiterature:
    """Builds the providers on the first search, so steps that never search build nothing."""

    def __init__(self, build: Callable[[], LiteraturePort]) -> None:
        self._build = build
        self._inner: LiteraturePort | None = None

    async def search(self, queries: list[str], *, limit: int, year_min: int = 0) -> SearchReport:
        if self._inner is None:
            self._inner = self._build()
        return await self._inner.search(queries, limit=limit, year_min=year_min)

    async def expand(self, seeds: list[Paper], *, per_seed: int) -> SearchReport:
        if self._inner is None:
            self._inner = self._build()
        expand = getattr(self._inner, "expand", None)
        if expand is None:  # a test double without citation links
            return SearchReport(skipped=[p.paper_id or p.title for p in seeds])
        return await expand(seeds, per_seed=per_seed)

    async def follow(self, seed: Paper, edge: str, *, limit: int) -> SearchReport:
        if self._inner is None:
            self._inner = self._build()
        follow = getattr(self._inner, "follow", None)
        if follow is None:  # a test double without citation links
            return SearchReport(skipped=[seed.paper_id or seed.title])
        return await follow(seed, edge, limit=limit)


@dataclass
class Kit:
    """Process-wide: the seams a test replaces."""

    literature: LiteratureFactory = literature_from_integrations
    sleep: Sleep = asyncio.sleep


@dataclass(frozen=True)
class Job:
    """The parameters of one run, read from the create request."""

    topic: str
    domains: tuple[str, ...]
    constraints: tuple[str, ...]
    prompts: PromptLoader


def _invalid(message: str) -> StepError:
    return StepError(INVALID_PARAMS, message)


def _strings(params: dict[str, Any], key: str, limit: int, chars: int | None = None) -> list[str]:
    value = params.get(key, [])
    if (
        not isinstance(value, list)
        or len(value) > limit
        or not all(isinstance(v, str) and (chars is None or len(v) <= chars) for v in value)
    ):
        size = f" of at most {chars} characters" if chars else ""
        raise _invalid(f"inputs.params.{key} must be at most {limit} strings{size}")
    return value


def read_job(ctx: RunContext) -> Job:
    """Topic, domains and the research-lead lines (guidance, then send-back feedback)."""
    params = ctx.params
    topic = params.get("topic")
    if not isinstance(topic, str) or not TOPIC_MIN <= len(topic.strip()) <= TOPIC_MAX:
        raise _invalid(f"inputs.params.topic must be {TOPIC_MIN} to {TOPIC_MAX} characters")
    domains = [d.strip() for d in _strings(params, "domains", MAX_DOMAINS) if d.strip()]
    guidance = _strings(params, "guidance", MAX_GUIDANCE_LINES, MAX_GUIDANCE_CHARS)
    notes = [f"Research lead: {g.strip()}" for g in guidance if g.strip()]
    notes += [
        f"Feedback from a later stage: {f.note.strip()}"
        for f in ctx.request.inputs.feedback
        if f.note and f.note.strip()
    ]
    roles = run_domain([*domains, ctx.profile.domain or ""], ctx.settings.prompt_domain)
    prompts = PromptLoader(ctx.settings.prompt_domain, None, roles)
    return Job(topic.strip(), tuple(domains), tuple(notes), prompts)
