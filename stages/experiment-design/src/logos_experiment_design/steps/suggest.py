"""Suggest: reference public datasets beside the plan, for three purposes.

The step runs after ``lock`` and only for a run with a data card. One search looks for the concepts
of the selected hypotheses (metadata only, never a data row); code then derives a view for each
purpose that applies. The suggestions are a separate artifact: they never change the plan, never
gate the run and no dataset is imported.
"""

import json
from collections.abc import Callable

from logos_contract.artifacts import Candidate, Candidates, DataCard, DataSuggestions
from logos_discovery.own import is_own_dataset
from logos_discovery.pipeline import DiscoveryError, discover
from logos_discovery.render import render_candidates
from logos_engine import (
    ProviderError,
    ProviderUnavailable,
    RunContext,
    StageCapReached,
    StepResult,
)

from logos_experiment_design.contracts import WorkflowError
from logos_experiment_design.data_card import stored_card
from logos_experiment_design.inputs import selected_hypotheses
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.workspace import Workspaces

DATA_SUGGESTIONS = "data_suggestions.json"
DATA_SUGGESTIONS_MD = "data_suggestions.md"
MAX_CONCEPTS = 6  # the most concepts a search brief holds
SESOI_POWER = "sesoi-power-"  # the id prefix of the finding that the sample cannot detect the SESOI

PURPOSES = {
    "replication": (
        "Replication",
        "Public datasets that measure the same concepts, to repeat the analysis on other data. "
        "The dataset of this run is left out.",
    ),
    "missing_construct": (
        "Missing constructs",
        "Public datasets with a column for a concept that the dataset of this run does not "
        "measure.",
    ),
    "power": (
        "Larger samples",
        "The review found that the confirmation rows of this run cannot detect the smallest "
        "effect of interest. These public datasets have more rows than this run.",
    ),
}


def _key(text: str) -> str:
    return " ".join(text.split()).casefold()


def concepts_of(hypotheses: list[dict]) -> tuple[list[str], set[str]]:
    """The concept names to search for, at most ``MAX_CONCEPTS``, and the unmeasured ones.

    A concept comes from a hypothesis construct; a name that appears twice (ignoring case) counts
    once, and it is unmeasured only when no hypothesis measures it. Unmeasured concepts come
    first. When no hypothesis has constructs, the names of its variables stand in.
    """
    names: dict[str, str] = {}
    measured: set[str] = set()
    for hypothesis in hypotheses:
        for construct in hypothesis.get("constructs") or []:
            key = _key(construct["concept"])
            names.setdefault(key, " ".join(construct["concept"].split()))
            if construct["fit"] != "unmeasured":
                measured.add(key)
    unmeasured = {key for key in names if key not in measured}
    if not names:
        for hypothesis in hypotheses:
            variables = hypothesis.get("variables") or {}
            for role in ("outcome", "exposure", "covariates"):
                for name in variables.get(role) or []:
                    names.setdefault(_key(name), " ".join(name.split()))
    ordered = [k for k in names if k in unmeasured] + [k for k in names if k not in unmeasured]
    return [names[k] for k in ordered[:MAX_CONCEPTS]], {names[k] for k in unmeasured}


def _is_own(candidate: Candidate, card: DataCard) -> bool:
    return is_own_dataset(candidate, title=card.title, citation=card.source.citation)


def _power_needed(store: RunStore) -> bool:
    """The final review's code checks found that the confirmation rows cannot detect the SESOI."""
    try:
        findings = json.loads(store.read(5, "deterministic_findings.json"))
    except (FileNotFoundError, WorkflowError):
        return False
    return any(str(f.get("id", "")).startswith(SESOI_POWER) for f in findings)


def _view(found: Candidates, purpose: str, keep: Callable[[Candidate], bool]) -> Candidates:
    kept = [c for c in found.candidates if keep(c)]
    return found.model_copy(update={"purpose": purpose, "candidates": kept})


def _views(
    found: Candidates, card: DataCard, unmeasured: set[str], power: bool
) -> list[Candidates]:
    """One view per purpose that applies; the run's own dataset is in none of them."""
    found = found.model_copy(
        update={"candidates": [c for c in found.candidates if not _is_own(c, card)]}
    )
    views = [_view(found, "replication", lambda c: True)]
    if unmeasured:
        views.append(
            _view(
                found,
                "missing_construct",
                lambda c: any(c.concept_columns.get(name) for name in unmeasured),
            )
        )
    if power:
        views.append(
            _view(found, "power", lambda c: c.n_rows is not None and c.n_rows > card.n_rows)
        )
    return views


def _markdown(views: list[Candidates], card: DataCard, gaps: list[str]) -> str:
    lines = [
        "# Data suggestions",
        "",
        "Public datasets found from repository metadata only. They do not change the plan, and "
        "none was imported.",
        "",
    ]
    for view in views:
        heading, why = PURPOSES[view.purpose]
        lines += [f"## {heading}", "", why, ""]
        if view.purpose == "power":
            lines += [f"This run has {card.n_rows} rows.", ""]
            lines += [
                f"- {c.candidate_id}: {c.n_rows} rows here, {card.n_rows} rows in this run"
                for c in view.candidates
            ]
            lines += [""] if view.candidates else []
        lines += [
            ("#" + line if line.startswith("## ") else line) for line in render_candidates(view)
        ]
    if gaps:
        lines += ["## Gaps", "", *(f"- {gap}" for gap in gaps), ""]
    return "\n".join(lines)


def _problem(hypotheses: list[dict], card: DataCard) -> dict:
    problem: dict = {"hypotheses": [h["statement"] for h in hypotheses]}
    if card.unit_of_observation:
        problem["unit_of_observation"] = card.unit_of_observation
    return problem


def suggest(ctx: RunContext, store: RunStore) -> StepResult:
    if not ctx.settings.suggest or store.state.role != "analysis":
        return StepResult()
    hypotheses = selected_hypotheses(ctx)
    concepts, unmeasured = concepts_of(hypotheses)
    if len(concepts) < 2:
        return StepResult(gaps=["data suggestions: the hypotheses name fewer than 2 concepts"])
    card = stored_card(store.path)
    try:
        found = discover(
            ctx,
            _problem(hypotheses, card),
            purpose="replication",
            concepts=concepts,
            widen=False,
            per_source=ctx.settings.suggest_per_source,
            max_shown=ctx.settings.suggest_max_shown,
            max_bytes=ctx.settings.suggest_max_bytes,
        )
    except DiscoveryError as exc:
        return StepResult(gaps=[f"data suggestions: the search could not start: {exc}"])
    except StageCapReached:
        return StepResult(
            gaps=["data suggestions: the stage token cap was reached during the search"]
        )
    except ProviderUnavailable:
        raise  # a transient outage: the engine pauses the run and resumes it
    except ProviderError as exc:
        # The plan is already locked: a failed model call leaves the run without suggestions.
        return StepResult(gaps=[f"data suggestions: a model call failed: {type(exc).__name__}"])
    views = _views(found, card, unmeasured, _power_needed(store))
    document = DataSuggestions(suggestions=views)
    return StepResult(
        outputs={
            DATA_SUGGESTIONS: document.model_dump(mode="json", by_alias=True),
            DATA_SUGGESTIONS_MD: _markdown(views, card, found.gaps),
        }
    )


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return suggest(ctx, spaces.open(ctx).store)
