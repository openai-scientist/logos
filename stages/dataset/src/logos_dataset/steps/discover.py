"""``discover``: when the run has no dataset, search public repositories for candidates.

A run that starts with a dataset skips this step and writes nothing. Otherwise the step writes the
ranked candidates for the researcher to choose from (gate ``dataset_choice``) and, in a rerun
after "search again", searches with the researcher's note.
"""

from __future__ import annotations

from typing import Any

from logos_contract import PLATFORM_DATASET
from logos_contract.artifacts.discovery import Candidate, Candidates
from logos_discovery.pipeline import DiscoveryError, discover
from logos_discovery.render import render
from logos_engine import RunContext, StepError, StepResult

from logos_dataset.case import read_case
from logos_dataset.jsonsafe import to_jsonable

STEP = "discover"
CANDIDATES = "candidates.json"
CANDIDATES_MD = "candidates.md"
FEEDBACK = "feedback.json"  # written by the gate after this step; read by the rerun
CHOICE = "choice.json"  # written by the gate: the chosen candidate id
NEEDS_DATASET = "This stage needs a dataset: start the run with a dataset version"
NO_DATASET_CHOSEN = "NO_DATASET_CHOSEN"
NO_DATASET_MESSAGE = (
    "No public dataset was chosen. Request access to a suggested dataset or upload your own, "
    "then start a new run."
)


def no_dataset() -> StepError:
    return StepError(NO_DATASET_CHOSEN, NO_DATASET_MESSAGE)


def is_open(candidate: Candidate) -> bool:
    """A candidate the Platform can import: open access and a file to download."""
    return candidate.access == "open" and candidate.file is not None


def read_candidates(ctx: RunContext) -> Candidates:
    return Candidates.model_validate(ctx.read_json(STEP, CANDIDATES))


def open_candidates(ctx: RunContext) -> list[Candidate]:
    return [c for c in read_candidates(ctx).candidates if is_open(c)]


def has_candidates(ctx: RunContext) -> bool:
    return ctx.exists(STEP, CANDIDATES)


def _problem(ctx: RunContext) -> dict[str, Any]:
    """What the search is about; without a case problem the run has nothing to search for."""
    try:
        case = read_case(ctx)
    except StepError:
        case = None
    if case is None or case.problem is None:
        raise StepError("VALIDATION_ERROR", NEEDS_DATASET)
    return {
        "problem": case.problem.text,
        "context": case.context,
        "domains": case.domains,
        "constraints": case.constraints,
    }


def _note(ctx: RunContext) -> str | None:
    if not ctx.exists(STEP, FEEDBACK):
        return None
    doc = ctx.read_json(STEP, FEEDBACK)
    text = str(doc.get("text") or "").strip()
    return text if doc.get("attempt") == ctx.attempt - 1 and text else None


def run(ctx: RunContext) -> StepResult:
    if ctx.input(PLATFORM_DATASET) is not None:
        return StepResult()
    if not ctx.settings.discover:
        raise no_dataset()
    try:
        found = discover(
            ctx,
            _problem(ctx),
            note=_note(ctx),
            per_source=ctx.settings.discover_per_source,
            max_shown=ctx.settings.discover_max_shown,
            max_bytes=ctx.settings.discover_max_bytes,
        )
    except DiscoveryError as exc:
        raise StepError(
            "DISCOVERY_FAILED",
            f"The search for a public dataset could not start: {exc}. "
            "Try again, or upload your own dataset.",
        ) from None
    return StepResult(
        outputs={
            CANDIDATES: to_jsonable(found.model_dump(mode="json", by_alias=True)),
            CANDIDATES_MD: render(found),
        }
    )
