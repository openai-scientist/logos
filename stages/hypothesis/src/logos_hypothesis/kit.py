"""What the steps need besides the run context: process settings, test seams and run parameters."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_contract.case import ResearchCase
from logos_engine import RunContext, StepError

from logos_hypothesis.dataset_inputs import DatasetContext, read_dataset
from logos_hypothesis.literature.models import LiteraturePort, Paper, SearchReport
from logos_hypothesis.literature.providers.http import ProviderError
from logos_hypothesis.literature.search import build_literature
from logos_hypothesis.pipeline.models import CaseContext, Sleep
from logos_hypothesis.prompts.loader import PromptLoader, run_domain
from logos_hypothesis.settings import HypothesisSettings

MAX_DOMAINS = 6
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

    async def lookup(self, dois: list[str]) -> SearchReport:
        if self._inner is None:
            self._inner = self._build()
        lookup = getattr(self._inner, "lookup", None)
        if lookup is None:  # a test double without a DOI lookup
            return SearchReport(skipped=list(dois))
        return await lookup(dois)

    async def title_of_doi(self, doi: str) -> str:
        if self._inner is None:
            self._inner = self._build()
        title_of_doi = getattr(self._inner, "title_of_doi", None)
        if title_of_doi is None:  # a test double without a DOI registry
            raise ProviderError("doi_registry: not available")
        return await title_of_doi(doi)

    async def lookup_id(self, provider: str, source_id: str) -> SearchReport:
        if self._inner is None:
            self._inner = self._build()
        lookup_id = getattr(self._inner, "lookup_id", None)
        if lookup_id is None:  # a test double without an id lookup
            return SearchReport(skipped=[source_id])
        return await lookup_id(provider, source_id)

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
    #: The brief and the data card of a dataset run; None for a literature-only run.
    dataset: DatasetContext | None = None
    #: The settled case beyond the problem: intent, context, references, the charter's reading.
    case: CaseContext = CaseContext()


DATASET_RULE = (
    "Dataset: hypotheses must be testable with the variables listed in the dataset block; the "
    "data are observational, so a claim is an association or a group difference, not an effect "
    "of an intervention."
)


def _unmeasured(dataset: DatasetContext) -> list[str]:
    return [f"Not measured in the dataset: {c}" for c in dataset.brief.objective.unmeasured]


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
    """Problem, domains and the research-lead lines (case constraints, guidance, send-back
    feedback), from the run's settled case."""
    params = ctx.params
    try:
        case = ResearchCase.from_params(params)
    except ValueError as exc:
        raise _invalid(str(exc)) from None
    if case.problem is None:  # a settled case always has one; the type says it may not
        raise _invalid("inputs.params.case has no problem")
    dataset = read_dataset(ctx, case)
    # The problem of the case is the topic, with or without a dataset; the brief supplies the
    # variables and the data card, not the objective.
    domains = [d.strip() for d in case.domains if d.strip()][:MAX_DOMAINS]
    if dataset is not None and not domains:
        domains = [d.strip() for d in dataset.brief.domains if d.strip()][:MAX_DOMAINS]
    guidance = _strings(params, "guidance", MAX_GUIDANCE_LINES, MAX_GUIDANCE_CHARS)
    notes = [c.strip() for c in case.constraints]
    notes += [DATASET_RULE, *_unmeasured(dataset)] if dataset is not None else []
    notes += [f"Research lead: {g.strip()}" for g in guidance if g.strip()]
    notes += [
        f"Feedback from a later stage: {f.note.strip()}"
        for f in ctx.request.inputs.feedback
        if f.note and f.note.strip()
    ]
    roles = run_domain([*domains, ctx.profile.domain or ""], ctx.settings.prompt_domain)
    prompts = PromptLoader(ctx.settings.prompt_domain, None, roles)
    charter = case.charter
    case_context = CaseContext(
        intent_kind=case.intent.kind.value,
        intent_text=case.intent.text.strip(),
        context=case.context.strip(),
        assumptions=tuple(charter.assumptions) if charter else (),
        objectives=tuple(charter.objectives) if charter else (),
        scope_out=tuple(charter.scope_out) if charter else (),
        success_criteria=tuple(charter.success_criteria) if charter else (),
        references=tuple(case.references),
        clarifications=tuple(case.clarifications),
        amendments=tuple(case.amendments),
    )
    topic = case.problem.text.strip()
    return Job(topic, tuple(domains), tuple(notes), prompts, dataset, case_context)
