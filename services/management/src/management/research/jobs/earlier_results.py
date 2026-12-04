"""What the owner's earlier runs on the same data asked and found, for the hypothesis stage.

The stage that chooses what to study is told, for each earlier run of the same owner on the same
data (the same file sha256 or the same content hash) whose envelope was unsealed, every claim its
locked plan tested: the columns, the scope and the rows it spoke for, and what the unsealed result
found as that run's execution report gave it (the verdict, the assessment, the estimate with its
interval, the headline with its strongest limit, and the next step it named). A run of another
owner is never told here: it stays a count in ``prior_unseals``. Nothing sealed is read: a run
without an unseal is not listed, and a claim whose report holds no result is listed without one."""

from typing import Any
from uuid import UUID

from logos_contract import EarlierResult
from logos_contract.artifacts import claim_scope
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan, EvidenceBundle
from sqlalchemy import select

from management.core.errors import APIError
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.jobs.prior_unseals import (
    DESIGN_ENGINE_KEY,
    PLAN_SCHEMA,
    unsealed_on_same_data,
)
from management.research.models import ResearchRun, StageRun
from management.research.seal import latest_artifact, latest_seal, run_split_digest

EXECUTION_ENGINE_KEY = "execution"
BUNDLE_SCHEMA = HANDOFF_SCHEMAS[EvidenceBundle]
#: The stage statuses whose artifact holds the run's report: accepted first, then completed.
_REPORTED = ("ACCEPTED", "COMPLETED")


async def _body(db, app_state, run_id: UUID, engine_key: str, schema: str) -> bytes | None:
    """The newest artifact of one schema from the newest accepted, else completed, stage run of
    one engine; None without one."""
    for status in _REPORTED:
        stage = await db.scalar(
            select(StageRun)
            .where(
                StageRun.research_run_id == run_id,
                StageRun.engine_key == engine_key,
                StageRun.status == status,
            )
            .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
            .limit(1)
        )
        artifact = await latest_artifact(db, stage, schema) if stage is not None else None
        if artifact is not None:
            chunks = [chunk async for chunk in app_state.file_store.open(artifact.storage_key)]
            return b"".join(chunks)
    return None


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _found(bundle: EvidenceBundle | None, experiment_id: str | None) -> dict[str, Any]:
    """What the report of a run found for one main program: empty when it holds no result."""
    if bundle is None or bundle.ended_blind or experiment_id is None:
        return {}
    verdict = next(
        (
            v
            for v in bundle.verdicts
            if v.get("experiment_id") == experiment_id and v.get("assessment") is not None
        ),
        None,
    )
    result = next(
        (
            r
            for r in bundle.confirmatory_results
            if r.get("experiment_id") == experiment_id and r.get("kind", "main") == "main"
        ),
        None,
    )
    estimate = (result or {}).get("estimate") or {}
    if verdict is None:
        return {}
    return {
        "statement": verdict.get("statement"),
        "verdict": verdict.get("verdict"),
        "assessment": (verdict.get("assessment") or {}).get("value"),
        "assessment_codes": [str(c) for c in (verdict.get("assessment") or {}).get("codes") or []],
        "assessment_reason": (verdict.get("assessment") or {}).get("reason"),
        "metric": estimate.get("metric"),
        "estimate": _number(estimate.get("value")),
        "ci_low": _number(estimate.get("ci_low")),
        "ci_high": _number(estimate.get("ci_high")),
        "headline": (verdict.get("headline") or {}).get("text"),
        "next_step": verdict.get("next_step"),
        "next_step_note": verdict.get("next_step_note"),
    }


async def _rows_of(db, app_state, run: ResearchRun) -> str | None:
    """The digest of the split of a run: its seal's, else the one of its data card. The hypothesis
    stage runs before any seal, and the split is drawn from the file, so the card gives it."""
    seal = await latest_seal(db, run)
    if seal is not None and seal.split_mask_sha256:
        return seal.split_mask_sha256
    try:
        return await run_split_digest(db, app_state, run)
    except APIError:  # a card that cannot be read leaves the rows unknown
        return None


async def _results_of(db, app_state, run_id: UUID, rows: str | None) -> list[EarlierResult]:
    """The claims of one earlier run with what its report found; empty when its plan is
    unreadable."""
    try:
        body = await _body(db, app_state, run_id, DESIGN_ENGINE_KEY, PLAN_SCHEMA)
        plan = AnalysisPlan.model_validate_json(body) if body else None
    except (ValueError, OSError):
        plan = None
    if plan is None:
        return []
    try:
        body = await _body(db, app_state, run_id, EXECUTION_ENGINE_KEY, BUNDLE_SCHEMA)
        bundle = EvidenceBundle.model_validate_json(body) if body else None
    except (ValueError, OSError):
        bundle = None
    unsealed_at = await db.scalar(
        select(EnvelopeUnseal.unsealed_at)
        .where(EnvelopeUnseal.research_run_id == run_id)
        .order_by(EnvelopeUnseal.unsealed_at.desc())
        .limit(1)
    )
    earlier_run = await db.get(ResearchRun, run_id)
    theirs = await _rows_of(db, app_state, earlier_run)
    found = []
    for hypothesis in plan.hypotheses:
        program = hypothesis.get("program") or {}
        estimand = hypothesis.get("estimand") or {}
        population = program.get("population") or []
        found.append(
            EarlierResult(
                run_id=str(run_id),
                hypothesis_id=str(hypothesis.get("id") or ""),
                claim_key=str(hypothesis.get("claim_key") or ""),
                exposure=[str(c) for c in program.get("exposure") or []],
                outcome=[str(c) for c in program.get("outcome") or []],
                covariates=[str(c) for c in program.get("covariates") or []],
                claim_scope=claim_scope(
                    estimand.get("effect_measure"), estimand.get("summary_measure"), population
                ),
                population=[dict(f) for f in population if isinstance(f, dict)],
                same_rows=theirs == rows if theirs and rows else None,
                unsealed_at=unsealed_at,
                **_found(bundle, program.get("experiment_id")),
            )
        )
    return found


async def earlier_results(db, app_state, run: ResearchRun) -> list[EarlierResult]:
    """The claims the owner's earlier unsealed runs on this run's data tested, oldest run first,
    with what each found; empty on a first run and for runs of other owners."""
    earlier = await unsealed_on_same_data(db, run)
    own = [run_id for run_id, owner in earlier if owner == run.created_by_user_id]
    if not own:
        return []
    rows = await _rows_of(db, app_state, run)
    found: list[EarlierResult] = []
    for run_id in own:
        found.extend(await _results_of(db, app_state, run_id, rows))
    return found
