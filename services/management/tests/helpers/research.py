import hashlib
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

from httpx import AsyncClient
from logos_contract import EventEnvelope, Intent, Problem, ResearchCase
from sqlalchemy import func, select

from management.identity.models import User
from management.infra.file_store import put_json
from management.projects.models import Project
from management.research.case import new_case
from management.research.models import FrameReview, ModelProfile, ResearchRun, RunArtifact, StageRun
from management.research.orchestrator import apply_engine_event, start_research_run
from management.research.platform_settings import PlatformSettings
from management.research.service import apply_run_status, pending_frame_review
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

#: A new run's token budget and the most a run may have: the Platform's defaults.
RUN_BUDGET = PlatformSettings().run_default_token_budget
MAX_BUDGET = PlatformSettings().run_max_token_budget

REVIEW = {
    "frame": "Exam performance",
    "items": {
        "variables.exam_score.role": {"value": "outcome", "status": "proposed"},
        "variables.school.role": {"value": "cluster", "status": "proposed"},
        "questions.q1": {"value": {"text": "Does study time matter?"}, "status": "proposed"},
    },
}


def case_dict(problem: str | None = "Compare two retrieval methods", **more) -> dict:
    """A research case as a run stores it: settled with `problem`, or (None) a draft that still
    has to explore its dataset."""
    case = ResearchCase(
        status="settled" if problem else "draft",
        intent=Intent(
            kind="compare" if problem else "explore_dataset",
            text="Choose a retrieval method to use",
        ),
        problem=Problem(text=problem) if problem else None,
        domains=["ml"],
        dataset_version_id=None if problem else str(uuid4()),
    )
    return case.model_dump(mode="json") | more


async def ready_project(client: AsyncClient, session: dict) -> tuple[dict, dict]:
    """A project with one dataset version, ready for a topic run."""
    project = await create_project(client, session)
    dataset = (await upload_dataset(client, session, project["id"])).json()["data"]
    return project, dataset["latest_version"]


async def start_run(client: AsyncClient, session: dict, project_id: str, _version_id: str, **more):
    """Start a run through the fake engines the `harness` fixture installs."""
    app = client._transport.app  # noqa: SLF001 - the client was built by the harness
    async with app.state.session_factory() as db:
        if await db.scalar(select(ModelProfile.id).limit(1)) is None:
            await seed_models(
                SimpleNamespace(factory=app.state.session_factory, app=app), session["user"]["id"]
            )
    body = {
        "problem": "Does study time affect exam performance?",
        "intent": {"kind": "test", "text": "Check whether study time explains exam scores"},
        "domains": ["education"],
        "review_mode": "light",
        **more,
    }
    return await client.post(
        f"{PROJECTS}/{project_id}/runs",
        json=body,
        headers=mutation_headers(session["csrf_token"]),
    )


async def report(
    client: AsyncClient,
    run_id: str,
    *,
    status: str,
    tokens_used: int | None = None,
    message: str | None = None,
    review: dict | None = None,
    review_sequence: int | None = None,
) -> None:
    """Move a run to `status` the way an engine report would, without an engine.

    `failed:<stage>` words the failure message; `review` opens a frame review request.
    """
    app = client._transport.app  # noqa: SLF001 - the client was built by the harness
    state, _, stage = status.partition(":")
    async with app.state.session_factory() as db:
        run = await db.get(ResearchRun, UUID(run_id))
        await apply_run_status(
            db,
            run,
            state,
            tokens_used=tokens_used,
            message=message or (f"Failed at stage: {stage}" if stage else None),
        )
        if (
            state == "awaiting_review"
            and review is not None
            and await pending_frame_review(db, run.id) is None
        ):
            newest = await db.scalar(
                select(func.max(FrameReview.sequence)).where(FrameReview.run_id == run.id)
            )
            review_id = uuid4()
            key = f"projects/{run.project_id}/runs/{run.id}/reviews/{review_id}/request.json"
            await put_json(app.state.file_store, key, review)
            db.add(
                FrameReview(
                    id=review_id,
                    run_id=run.id,
                    sequence=review_sequence or int(newest or 0) + 1,
                    request_storage_key=key,
                )
            )
        await db.commit()


async def seed_artifact(
    harness,
    run_id: str,
    *,
    kind: str = "other",
    filename: str = "results.json",
    body: bytes = b"{}",
) -> dict:
    """Store a result file for a run, as an engine delivery would leave it."""
    key = f"projects/test/runs/{run_id}/artifacts/{uuid4().hex}/{filename}"

    async def chunks():
        yield body

    stored = await harness.app.state.file_store.put(key, chunks())
    async with harness.factory() as db:
        artifact = RunArtifact(
            run_id=UUID(run_id),
            kind=kind,
            filename=filename,
            content_type="application/octet-stream",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=hashlib.sha256(body).hexdigest(),
        )
        db.add(artifact)
        await db.commit()
        return {"id": str(artifact.id), "filename": filename}


def lifecycle(kind, *, phase=None, payload=None, seq=1):
    return EventEnvelope(
        source_seq=seq,
        type=kind,
        event_class="lifecycle",
        phase=phase,
        payload=payload or {},
        occurred_at=datetime.now(UTC),
    )


@asynccontextmanager
async def open_pipeline(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        # Core state-machine checks precede the HTTP ingress task; replay events directly.
        for fake in fakes.values():
            fake.callback_transport = None
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project_data = await create_project(client, session)
        await seed_models(harness, session["user"]["id"])
        async with harness.factory() as db:
            project = await db.get(Project, UUID(project_data["id"]))
            user = await db.get(User, UUID(session["user"]["id"]))
            run = await start_research_run(
                db,
                harness.app.state,
                project=project,
                principal=SimpleNamespace(user=user),
                case=new_case(
                    intent=Intent(kind="compare", text="Choose a retrieval method to use"),
                    problem="Compare two retrieval methods",
                    context="",
                    constraints=[],
                    references=[],
                    domains=["ml"],
                    dataset_version_id=None,
                ),
                interaction_mode="light",
                token_budget=4_000_000,
                pipeline_key="default",
            )
            await db.commit()
            stage = await db.scalar(select(StageRun).where(StageRun.research_run_id == run.id))
            yield harness, db, run, stage, fakes


@asynccontextmanager
async def open_pipeline_api(tmp_path, *, scripted=False):
    """Public API fixture shared by timeline and researcher-interaction checks."""
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        if scripted:
            for fake in fakes.values():
                fake.scripted()
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            response = await client.post(
                f"{PROJECTS}/{project['id']}/runs",
                json={
                    "problem": "Compare two retrieval methods",
                    "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
                    "domains": ["ml"],
                    "interaction_mode": "light",
                },
                headers=mutation_headers(session["csrf_token"]),
            )
            assert response.status_code == 201, response.text
            run = response.json()["data"]
            yield harness, client, session, project, run, fakes


async def make_scheduled_stages_due(harness, run_id: str) -> None:
    """Move time past the wait of every automatic rerun that still waits (`start_after`)."""
    async with harness.factory() as db:
        rows = await db.scalars(
            select(StageRun).where(
                StageRun.research_run_id == UUID(run_id), StageRun.status == "PENDING"
            )
        )
        for row in rows:
            if "start_after" in row.config_snapshot:
                row.config_snapshot = row.config_snapshot | {
                    "start_after": (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
                }
        await db.commit()


async def publish(db, run, stage, schema="hypothesis.hypotheses/v1"):
    artifact = RunArtifact(
        id=uuid4(),
        run_id=run.id,
        stage_run_id=stage.id,
        schema_id=schema,
        version=1,
        is_primary=True,
        kind="other",
        filename="result.json",
        content_type="application/json",
        storage_key=uuid4().hex,
        size_bytes=2,
        sha256="0" * 64,
    )
    db.add(artifact)
    await db.flush()
    await apply_engine_event(
        db,
        stage,
        lifecycle("run.published", phase="published", payload={"artifact_id": str(artifact.id)}),
    )
    return artifact
