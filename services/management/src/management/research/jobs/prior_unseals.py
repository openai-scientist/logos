"""Which claims earlier runs already unsealed on the same dataset file.

A stage cannot see other runs, so the Platform tells a new experiment design or execution stage run
which claims were tested before: other runs of the same owner whose dataset file has the same
content hash and whose envelope was unsealed, grouped by the claim key and scope of their locked
plan. The answer holds run ids and counts only, never a result. It labels a run and prevents
nothing."""

from uuid import UUID

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN, PriorUnseal
from logos_contract.artifacts import claim_scope
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import ResearchRun, StageRun
from management.research.seal import latest_artifact

DESIGN_ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
#: The stage runs that get the label.
LABELLED_ENGINES = (DESIGN_ENGINE_KEY, "execution")
PLAN_SCHEMA = HANDOFF_SCHEMAS[AnalysisPlan]
#: Stands for a run whose locked plan cannot be read: it is counted under an empty key.
UNREADABLE = ("", "")


async def _claims(db, app_state, run_id: UUID) -> set[tuple[str, str]]:
    """The (claim key, claim scope) of each hypothesis in the newest accepted plan of a run."""
    design = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run_id,
            StageRun.engine_key == DESIGN_ENGINE_KEY,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    artifact = await latest_artifact(db, design, PLAN_SCHEMA) if design is not None else None
    if artifact is None:
        return {UNREADABLE}
    try:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        plan = AnalysisPlan.model_validate_json(body)
        found = {
            (
                hypothesis["claim_key"],
                claim_scope(
                    (hypothesis.get("estimand") or {}).get("effect_measure"),
                    (hypothesis.get("estimand") or {}).get("summary_measure"),
                    (hypothesis.get("program") or {}).get("population") or [],
                ),
            )
            for hypothesis in plan.hypotheses
        }
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return {UNREADABLE}
    return found or {UNREADABLE}


async def prior_unseals(db, app_state, run: ResearchRun) -> list[PriorUnseal]:
    """The earlier unsealed claims on this run's dataset file; empty on a first run."""
    if run.dataset_version_id is None:
        return []
    version = await db.get(DatasetVersion, run.dataset_version_id)
    earlier = await db.scalars(
        select(ResearchRun.id)
        .join(DatasetVersion, DatasetVersion.id == ResearchRun.dataset_version_id)
        .where(
            ResearchRun.created_by_user_id == run.created_by_user_id,
            ResearchRun.id != run.id,
            DatasetVersion.sha256 == version.sha256,
            ResearchRun.id.in_(select(EnvelopeUnseal.research_run_id)),
        )
        .order_by(ResearchRun.created_at, ResearchRun.id)
    )
    groups: dict[tuple[str, str], list[str]] = {}
    for run_id in earlier.all():
        for group in sorted(await _claims(db, app_state, run_id)):
            groups.setdefault(group, []).append(str(run_id))
    return [
        PriorUnseal(claim_key=key, claim_scope=scope, run_ids=ids, count=len(ids))
        for (key, scope), ids in sorted(groups.items())
    ]
