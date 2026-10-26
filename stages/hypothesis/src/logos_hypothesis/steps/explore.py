"""Explore: a registry screen of the card's variable pairs on the exploration rows (before stage 8).

Only a dataset run whose card has a split explores. The runner computes the screen; the stage
stores the patterns it found and never sees a row. A job that fails leaves a gap and the run goes
on without patterns.
"""

from __future__ import annotations

from logos_contract import JobRequest
from logos_contract.jobs import ExploreAsk
from logos_engine import RunContext, StepResult
from logos_engine.publish import PlatformError

from logos_hypothesis.dataset_inputs import PATTERNS_FILE, read_dataset
from logos_hypothesis.kit import Kit


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    dataset = read_dataset(ctx)
    if dataset is None or dataset.card.split is None:
        return StepResult()
    card, settings = dataset.card, ctx.settings
    request = JobRequest(
        kind="explore",
        dataset_version_id=card.source.dataset_version_id or "",
        snapshot_sha256=card.source.sha256,
        card=card,
        explore=ExploreAsk(max_pairs=settings.explore_max_pairs),
    )
    try:
        result = await ctx.run_job(request, timeout_seconds=settings.explore_timeout_seconds)
    except PlatformError as exc:
        return StepResult(gaps=[f"the exploration screen did not run: {exc}"])
    if result.status != "done" or result.patterns is None:
        why = result.error or result.status
        return StepResult(gaps=[f"the exploration screen did not finish ({why}): no patterns"])
    document = {
        "schema_version": 1,
        "snapshot_sha256": card.source.sha256,
        "patterns": [p.model_dump(mode="json", by_alias=True) for p in result.patterns],
    }
    return StepResult(outputs={PATTERNS_FILE: document})
