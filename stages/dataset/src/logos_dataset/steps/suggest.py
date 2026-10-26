"""``suggest``: after the data card, search public repositories for datasets that open another
hypothesis direction for the same problem.

The search sees the problem and the card's variable names and labels, never a value or a row. A
model turns the case problem and the card's title, unit and variable names and labels (metadata,
never values) into queries for public repositories, so those queries leave the machine. The run's
own dataset is left out. The result is a separate artifact: it never changes the card, never gates
the run and no dataset is imported. A failed search, or a stage token cap reached during it, leaves
a gap, never a failure. A transient provider outage and an exhausted budget propagate: the engine
pauses the run and resumes it.
"""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import DATASET_DATA_SUGGESTIONS, DataCard, DataSuggestions
from logos_contract.artifacts.discovery import Candidates
from logos_discovery.own import is_own_dataset
from logos_discovery.pipeline import DiscoveryError, discover
from logos_discovery.render import render_candidates
from logos_engine import (
    ProviderError,
    ProviderUnavailable,
    RunContext,
    StageCapReached,
    StepError,
    StepResult,
)

from logos_dataset.case import read_case
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.steps.describe import CARD

STEP = "suggest"
DATA_SUGGESTIONS = "data_suggestions.json"
DATA_SUGGESTIONS_MD = "data_suggestions.md"
MAX_VARIABLES = 60  # variables of the card named in the search problem
NOTE = (
    "The researcher already has the dataset described here. Look for other public datasets that "
    "measure determinants or outcomes of the problem that this dataset does not measure."
)


def _problem(ctx: RunContext, card: DataCard) -> dict[str, Any]:
    try:
        case = read_case(ctx)
    except StepError:
        case = None
    problem: dict[str, Any] = {"dataset": card.title}
    if case is not None and case.problem is not None:
        problem["problem"] = case.problem.text
        problem["context"] = case.context
        problem["domains"] = case.domains
    if card.unit_of_observation:
        problem["unit_of_observation"] = card.unit_of_observation
    problem["variables"] = [
        {"name": v.name, "label": v.label} if v.label else {"name": v.name}
        for v in card.variables[:MAX_VARIABLES]
    ]
    return problem


def _markdown(found: Candidates) -> str:
    lines = [
        "# Data suggestions",
        "",
        "Public datasets for another hypothesis direction, found from repository metadata only. "
        "They do not change the data card, and none was imported.",
        "",
        *render_candidates(found),
    ]
    if found.gaps:
        lines += ["## Gaps", "", *(f"- {gap}" for gap in found.gaps), ""]
    return "\n".join(lines)


def run(ctx: RunContext) -> StepResult:
    if not ctx.settings.suggest or not ctx.exists("describe", CARD):
        return StepResult()
    card = DataCard.model_validate(ctx.read_json("describe", CARD))
    try:
        found = discover(
            ctx,
            _problem(ctx, card),
            purpose="new_direction",
            note=NOTE,
            widen=False,
            per_source=ctx.settings.discover_per_source,
            max_shown=ctx.settings.discover_max_shown,
            max_bytes=ctx.settings.discover_max_bytes,
        )
    except DiscoveryError as exc:
        return StepResult(gaps=[f"data suggestions: the search could not start: {exc}"])
    except StageCapReached:
        return StepResult(
            gaps=["data suggestions: the stage token cap was reached during the search"]
        )
    except ProviderUnavailable:
        raise
    except ProviderError as exc:
        return StepResult(gaps=[f"data suggestions: a model call failed: {type(exc).__name__}"])
    kept = [
        c
        for c in found.candidates
        if not is_own_dataset(c, title=card.title, citation=card.source.citation)
    ]
    found = found.model_copy(update={"candidates": kept})
    document = DataSuggestions(schema=DATASET_DATA_SUGGESTIONS, suggestions=[found])
    return StepResult(
        outputs={
            DATA_SUGGESTIONS: to_jsonable(document.model_dump(mode="json", by_alias=True)),
            DATA_SUGGESTIONS_MD: _markdown(found),
        }
    )
