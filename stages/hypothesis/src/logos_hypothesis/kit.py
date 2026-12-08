"""What the engine needs besides the run context: the literature seam and the run parameters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_contract.case import ResearchCase
from logos_contract.runs import GUIDANCE_MAX_CHARS, GUIDANCE_MAX_LINES
from logos_engine import RunContext, StepError
from logos_engine.harness import load_views

from logos_hypothesis.dataset_inputs import INVALID_PARAMS, DatasetContext, read_dataset
from logos_hypothesis.literature.models import LiteraturePort
from logos_hypothesis.literature.search import MultiSourceSearch, build_literature
from logos_hypothesis.settings import HypothesisSettings

MAX_DOMAINS = 6

LiteratureFactory = Callable[[RunContext, HypothesisSettings], LiteraturePort]


def literature_from_integrations(ctx: RunContext, settings: HypothesisSettings) -> LiteraturePort:
    """The configured providers; their keys are the run's integrations, never the environment."""
    keys = {name: value.get_secret_value() for name, value in ctx.integrations.items()}
    return build_literature(settings, cache_root=Path(settings.literature_cache_dir), api_keys=keys)


@dataclass
class Kit:
    """Process-wide: the seam a test replaces, and the open search of each run."""

    literature: LiteratureFactory = literature_from_integrations
    _open: dict[str, LiteraturePort] = field(default_factory=dict, repr=False)

    def literature_of(self, ctx: RunContext) -> LiteraturePort:
        """The one search of a run: a breaker keeps its count from one round to the next."""
        found = self._open.get(ctx.run_id)
        if found is None:
            found = self._open[ctx.run_id] = self.literature(ctx, ctx.settings)
        return found

    async def close_literature(self, run_id: str) -> None:
        """Forget the search of a run and close its client; the next call opens a new one."""
        found = self._open.pop(run_id, None)
        if isinstance(found, MultiSourceSearch):
            await found.aclose()


@dataclass(frozen=True)
class Job:
    """The parameters of one run, read from the create request."""

    topic: str
    domains: tuple[str, ...]
    constraints: tuple[str, ...]
    #: The brief and the data card of a dataset run; None for a literature-only run.
    dataset: DatasetContext | None = None


DATASET_RULE = (
    "Dataset: hypotheses must be testable with the variables of the dataset. The data are "
    "observational: a causal claim is allowed only as an effect under stated assumptions, and you "
    "name a third variable only when you can argue it."
)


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
    dataset = read_dataset(ctx)
    # The problem of the case is the topic, with or without a dataset; the card supplies the
    # variables, and the brief (when there is one) the chosen question.
    domains = [d.strip() for d in case.domains if d.strip()][:MAX_DOMAINS]
    if dataset is not None and dataset.brief is not None and not domains:
        domains = [d.strip() for d in dataset.brief.domains if d.strip()][:MAX_DOMAINS]
    guidance = _strings(params, "guidance", GUIDANCE_MAX_LINES, GUIDANCE_MAX_CHARS)
    notes = [c.strip() for c in case.constraints]
    notes += [DATASET_RULE] if dataset is not None else []
    notes += [f"Research lead: {g.strip()}" for g in guidance if g.strip()]
    notes += [
        f"Open request {r.request_id} from {r.source_stage_key}, in full: {r.text.strip()}"
        for r in ctx.request.inputs.open_requests
    ]
    views = load_views(ctx)
    notes += [
        f"Open request {r.record_id} from {r.from_scope} ({r.request_kind}): "
        f"{' '.join(r.reasons)} Act on it or decline it, and close it with "
        "project_request_settle and your reason."
        for r in (views.requests if views is not None else [])
        if r.to == "hypothesis"
    ]
    notes += [
        f"Feedback from a later stage: {f.note.strip()}"
        for f in ctx.request.inputs.feedback
        if f.note and f.note.strip()
    ]
    # An open case has no question yet: the goal is the topic, and the stage forms the question.
    topic = (case.problem.text if case.problem is not None else case.intent.text).strip()
    return Job(topic, tuple(domains), tuple(notes), dataset)
