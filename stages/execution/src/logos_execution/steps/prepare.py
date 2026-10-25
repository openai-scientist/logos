"""``prepare``: check the sealed spec and build the runner job request.

The run needs a seal in ``params.seal``. Without one the stage ends on an empty run with a gap and
queues no job. The index must have the exact bytes the seal names.
"""

from __future__ import annotations

import hashlib

from logos_contract import JobLimits, JobRequest, Seal
from logos_engine import RunContext, StepError, StepResult
from pydantic import ValidationError

from logos_execution import inputs

STEP = "prepare"
PREPARE = "prepare.json"
REQUEST = "request.json"
SEAL_INVALID = "SEAL_INVALID"
SEAL_MISMATCH = "SEAL_MISMATCH"
NO_SEAL_GAP = "prepare: no sealed spec; nothing was run"


def permutation_seed(seal: Seal) -> int:
    """The seed of the negative control, a fixed function of the seal."""
    return int.from_bytes(hashlib.sha256(seal.seal_id.encode()).digest()[:4], "big")


def run(ctx: RunContext) -> StepResult:
    raw = ctx.params.get("seal")
    if raw is None:
        return StepResult(
            outputs={PREPARE: {"sealed": False, "gaps": [NO_SEAL_GAP]}},
            gaps=[NO_SEAL_GAP],
        )
    try:
        seal = Seal.model_validate(raw)
    except ValidationError as exc:
        raise StepError(SEAL_INVALID, f"params.seal is not a seal: {exc}") from exc
    data = inputs.read_index_bytes(ctx)
    digest = hashlib.sha256(data).hexdigest()
    if digest != seal.spec_sha256:
        raise StepError(
            SEAL_MISMATCH,
            "The experiment index is not the one the seal names: "
            f"seal {seal.spec_sha256}, index {digest}.",
        )
    index = inputs.parse_index(data)
    card = inputs.read_card(ctx)
    inputs.read_hypotheses(ctx)  # fail now, not after the job
    settings = ctx.settings
    request = JobRequest(
        kind="execute",
        dataset_version_id=seal.dataset_version_id,
        snapshot_sha256=seal.snapshot_sha256,
        seal_id=seal.seal_id,
        spec_sha256=seal.spec_sha256,
        spec=index,
        card=card,
        seed=permutation_seed(seal),
        limits=JobLimits(
            min_residual_df=settings.min_residual_df,
            negative_control_k=settings.negative_control_k,
            max_seconds=settings.job_timeout_seconds,
        ),
    )
    return StepResult(
        outputs={
            PREPARE: {
                "sealed": True,
                "seal_id": seal.seal_id,
                "spec_sha256": seal.spec_sha256,
                "split_mask_sha256": seal.split_mask_sha256,
                "confirmatory": seal.confirmatory,
                "design": card.design.model_dump(mode="json") if card.design else None,
                "gaps": [],
            },
            REQUEST: request.model_dump(mode="json", by_alias=True),
        }
    )
