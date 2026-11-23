"""Which claims earlier runs already unsealed on the same data.

A stage cannot see other runs, so the Platform tells a new experiment design or execution stage run
which claims were tested before: other runs whose dataset file has the same sha256 or the same
content hash (the same data saved again) and whose envelope was unsealed, grouped by the columns
and scope of their locked plan. The run's own earlier plans count too once a send-back superseded
them after their lock was unsealed. A claim key follows the words a model chose for its concepts, so
the same columns can carry several; a plan that names no columns groups by its claim key. Each
group is told under the claim key this run gives those columns. Every look at the data spends it,
whoever looked, so runs of other owners count too. The runs of the same owner are listed by id; the
runs of other owners only as a count, never an id, an owner or a result. It labels a run and
prevents nothing."""

from typing import Any
from uuid import UUID

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN, HYPOTHESIS_HYPOTHESES, PriorUnseal
from logos_contract.artifacts import claim_scope, pair_key
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan, HypothesisSet, Lock
from sqlalchemy import or_, select

from management.datasets.models import DatasetVersion
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.seal import latest_artifact

DESIGN_ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
#: The stage runs that get the label.
LABELLED_ENGINES = (DESIGN_ENGINE_KEY, "execution")
PLAN_SCHEMA = HANDOFF_SCHEMAS[AnalysisPlan]
LOCK_SCHEMA = HANDOFF_SCHEMAS[Lock]
HYPOTHESIS_ENGINE_KEY = HYPOTHESIS_HYPOTHESES.split(".")[0]
#: Stands for a run whose locked plan cannot be read: it is counted under an empty key.
UNREADABLE = ("", "")


async def _accepted_body(db, app_state, run_id: UUID, engine_key: str, schema: str) -> bytes | None:
    """The newest accepted artifact of one schema from one stage of a run; None without one."""
    stage = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run_id,
            StageRun.engine_key == engine_key,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    artifact = await latest_artifact(db, stage, schema) if stage is not None else None
    if artifact is None:
        return None
    return b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])


def _group_of(hypothesis: dict[str, Any]) -> str:
    """The columns the locked program reads, or the claim key of a plan that names none."""
    program = hypothesis.get("program") or {}
    exposure, outcome = program.get("exposure"), program.get("outcome")
    return pair_key(exposure, outcome) if exposure and outcome else hypothesis["claim_key"]


async def _claims(db, app_state, run_id: UUID) -> dict[tuple[str, str], str]:
    """For the (columns, claim scope) of each hypothesis in the newest accepted plan of a run, the
    claim key that run gave it."""
    try:
        body = await _accepted_body(db, app_state, run_id, DESIGN_ENGINE_KEY, PLAN_SCHEMA)
    except OSError:
        return {UNREADABLE: ""}
    return _claims_of_plan(body)


async def _body(app_state, artifact: RunArtifact) -> bytes:
    return b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])


async def _spent_in_run(db, app_state, run: ResearchRun) -> dict[tuple[str, str], str]:
    """The claims of this run's own earlier plans whose lock was unsealed and that a send-back has
    since superseded. A plan still accepted is never counted against its own unseal."""
    opened = set(
        await db.scalars(
            select(EnvelopeUnseal.lock_id).where(EnvelopeUnseal.research_run_id == run.id)
        )
    )
    if not opened:
        return {}
    superseded = await db.scalars(
        select(StageRun).where(
            StageRun.research_run_id == run.id,
            StageRun.engine_key == DESIGN_ENGINE_KEY,
            StageRun.status == "SUPERSEDED",
        )
    )
    found: dict[tuple[str, str], str] = {}
    for stage in superseded:
        lock = await latest_artifact(db, stage, LOCK_SCHEMA)
        if lock is None:
            continue
        try:
            if Lock.model_validate_json(await _body(app_state, lock)).id not in opened:
                continue
            plan = await latest_artifact(db, stage, PLAN_SCHEMA)
            body = await _body(app_state, plan) if plan is not None else None
        except (ValueError, OSError):
            continue
        for group, claim_key in _claims_of_plan(body).items():
            found.setdefault(group, claim_key)
    return found


def _claims_of_plan(body: bytes | None) -> dict[tuple[str, str], str]:
    """For the (columns, claim scope) of each hypothesis in a plan, its claim key; an unreadable
    or missing plan counts under an empty key."""
    try:
        if body is None:
            return {UNREADABLE: ""}
        found = {
            (
                _group_of(hypothesis),
                claim_scope(
                    (hypothesis.get("estimand") or {}).get("effect_measure"),
                    (hypothesis.get("estimand") or {}).get("summary_measure"),
                    (hypothesis.get("program") or {}).get("population") or [],
                ),
            ): hypothesis["claim_key"]
            for hypothesis in AnalysisPlan.model_validate_json(body).hypotheses
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        return {UNREADABLE: ""}
    return found or {UNREADABLE: ""}


async def _claim_of_columns(db, app_state, run: ResearchRun) -> dict[str, str]:
    """The claim key this run's hypothesis set gives each pair of columns; empty when the run has
    no readable set, and earlier runs are then told under their own claim keys."""
    try:
        body = await _accepted_body(
            db, app_state, run.id, HYPOTHESIS_ENGINE_KEY, HANDOFF_SCHEMAS[HypothesisSet]
        )
        found = HypothesisSet.model_validate_json(body).hypotheses if body else []
    except (ValueError, OSError):
        return {}
    return {h.pair_key: h.claim_key for h in found if h.pair_key}


async def unsealed_on_same_data(db, run: ResearchRun) -> list[tuple[UUID, UUID | None]]:
    """The other runs on this run's data (the same file sha256 or the same content hash) whose
    envelope was unsealed, oldest first, each with its owner; empty when the run has no data."""
    if run.dataset_version_id is None:
        return []
    # The stage before this one is accepted in the same transaction that starts this one, and the
    # session writes nothing by itself: without this the run's own hypothesis set reads as absent.
    await db.flush()
    version = await db.get(DatasetVersion, run.dataset_version_id)
    same_data = [DatasetVersion.sha256 == version.sha256]
    if version.content_sha256:
        same_data.append(DatasetVersion.content_sha256 == version.content_sha256)
    earlier = await db.execute(
        select(ResearchRun.id, ResearchRun.created_by_user_id)
        .join(DatasetVersion, DatasetVersion.id == ResearchRun.dataset_version_id)
        .where(
            ResearchRun.id != run.id,
            or_(*same_data),
            ResearchRun.id.in_(select(EnvelopeUnseal.research_run_id)),
        )
        .order_by(ResearchRun.created_at, ResearchRun.id)
    )
    return [(run_id, owner_id) for run_id, owner_id in earlier.all()]


async def prior_unseals(db, app_state, run: ResearchRun) -> list[PriorUnseal]:
    """The earlier unsealed claims on this run's data, this run's own superseded plans included;
    empty on a first run. Runs of the same owner are listed by id; runs of other owners only add
    to a count."""
    earlier = await unsealed_on_same_data(db, run)
    spent = await _spent_in_run(db, app_state, run)
    if not earlier and not spent:
        return []
    version = await db.get(DatasetVersion, run.dataset_version_id)
    own: dict[tuple[str, str], list[str]] = {}
    others: dict[tuple[str, str], int] = {}
    earlier_key: dict[tuple[str, str], str] = {}
    for run_id, owner_id in earlier:
        claims = await _claims(db, app_state, run_id)
        for group in sorted(claims):
            earlier_key.setdefault(group, claims[group])
            if owner_id == run.created_by_user_id:
                own.setdefault(group, []).append(str(run_id))
            else:
                others[group] = others.get(group, 0) + 1
    for group in sorted(spent):
        earlier_key.setdefault(group, spent[group])
        own.setdefault(group, []).append(str(run.id))
    current = await _claim_of_columns(db, app_state, run)
    return [
        PriorUnseal(
            claim_key=current.get(group[0], earlier_key[group]),
            claim_scope=group[1],
            run_ids=own.get(group, []),
            count=len(own.get(group, [])) + others.get(group, 0),
            other_owner_count=others.get(group, 0),
            content_sha256=version.content_sha256,
        )
        for group in sorted(own.keys() | others.keys())
    ]
