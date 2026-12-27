"""The writing engine started from a research package: a manuscript run whose inputs are the
three documents the bridge builds (``bridge.build``), not the package of a run of the pipeline.

Everything after the start is the Platform's manuscript run as it is: the engine, its gates (the
researcher locks the claims and signs the paper off), its events and its export. What differs is
only where the inputs come from: the experiment result package and the literature are stored as
the run's input artifacts, the research case is the run's case, and the record says which
research package of which Execution Workspace they were built from."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_contract import PLATFORM_EXPERIMENT_RESULT, Decisions, Inputs
from logos_contract.artifacts.hypothesis import HYPOTHESIS_EVIDENCE
from logos_contract.artifacts.locked_plans import PLATFORM_LOCKED_PLANS
from sqlalchemy import select

from management.access.service import ensure_writable_project
from management.audit.service import record_audit
from management.core.errors import APIError
from management.projects.project_status import refresh_project_status
from management.research.admission import admit
from management.research.models import (
    WORKSPACE_PACKAGE_ORIGIN,
    ResearchRun,
    RunArtifact,
    active_run_filter,
)
from management.research.orchestrator import (
    artifact_ref,
    engine_capabilities,
    require_stage_inputs,
    start_stage,
)

#: what the record says of an input built from a research package
ORIGIN = WORKSPACE_PACKAGE_ORIGIN


async def _chunks(body: bytes) -> AsyncIterator[bytes]:
    yield body


async def _stored(
    db, app_state, run: ResearchRun, *, schema: str, filename: str, body: Any, primary: bool,
    origin: dict[str, Any],
) -> RunArtifact:  # fmt: skip
    data = json.dumps(body, ensure_ascii=False, indent=1).encode("utf-8")
    key = f"runs/{run.id}/inputs/{uuid4().hex}/{filename}"
    stored = await app_state.file_store.put(key, _chunks(data))
    made = RunArtifact(
        run_id=run.id,
        stage_run_id=None,
        schema_id=schema,
        version=1,
        is_primary=primary,
        artifact_metadata=origin,
        kind="other",
        filename=filename,
        content_type="application/json",
        storage_key=key,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
    )
    db.add(made)
    return made


async def start(
    db, app_state, *, project, user_id: UUID, erp: dict, case: dict, evidence: dict,
    token_budget: int, package: dict[str, Any], plans: list[dict[str, Any]] | None = None,
) -> ResearchRun:  # fmt: skip
    """Start the manuscript pipeline on the documents built from ``package`` (its object id,
    version and sha256, and the Workspace it came from). ``plans``: the locked plan files the
    submission package holds (``bridge.locked_plans``), given to an engine that takes them."""
    settings = app_state.settings
    key = (
        settings.writing_workspace_pipeline
        if settings.writing_workspace_pipeline in settings.pipelines
        else settings.manuscript_pipeline
    )
    pipeline = settings.pipelines.get(key)
    if not pipeline:
        raise APIError(422, "PIPELINE_NOT_FOUND", "No manuscript pipeline is configured")
    ensure_writable_project(project)
    held = await db.scalar(
        select(ResearchRun.status)
        .where(ResearchRun.project_id == project.id, active_run_filter())
        .limit(1)
    )
    if held == "awaiting_review":
        raise APIError(
            409, "RUN_ACTIVE",
            "A paper or run of this project waits for your decision. Accept it or stop it first, "
            "or write this paper in another project",
        )  # fmt: skip
    if held:
        raise APIError(409, "RUN_ACTIVE", "Wait for the run in progress to finish first")
    for config in pipeline:
        caps = await engine_capabilities(app_state, config.engine)
        if config.stage_key not in caps.stage_keys:
            raise APIError(
                409, "ENGINE_CONTRACT_MISMATCH", "Engine does not support the pipeline stage"
            )
    first = pipeline[0]
    caps = await engine_capabilities(app_state, first.engine)
    run = ResearchRun(
        project_id=project.id,
        created_by_user_id=user_id,
        research_case=case,
        status="running",
        pipeline_key=key,
        interaction_mode="light",
        iteration=1,
        token_budget=token_budget,
        started_at=datetime.now(UTC),
        review_mode="light",
        charter_status="skipped",
    )
    db.add(run)
    await db.flush()
    await admit(db, run)
    origin = {"origin": ORIGIN, **{k: str(v) for k, v in package.items()}}
    primary = await _stored(db, app_state, run, schema=PLATFORM_EXPERIMENT_RESULT,
                            filename="experiment_result.json", body=erp, primary=True,
                            origin=origin)  # fmt: skip
    cards = await _stored(db, app_state, run, schema=HYPOTHESIS_EVIDENCE, filename="evidence.json",
                          body=evidence, primary=False, origin=origin)  # fmt: skip
    given = [primary, cards]
    if plans and PLATFORM_LOCKED_PLANS in caps.input_schemas:
        given.append(
            await _stored(db, app_state, run, schema=PLATFORM_LOCKED_PLANS,
                          filename="locked_plans.json", body={"plans": plans}, primary=False,
                          origin=origin)
        )  # fmt: skip
    await db.flush()
    refs = [artifact_ref(app_state, first.engine, a, primary=a is primary) for a in given]
    await require_stage_inputs(db, app_state, caps, first.stage_key, refs)
    inputs = Inputs(
        artifacts=refs,
        decisions=Decisions(selection={}, note=None, actor="system", decided_by=None),
    )
    record_audit(
        db,
        actor_user_id=user_id,
        action="run.manuscript_started",
        resource_type="run",
        resource_id=run.id,
        project_id=project.id,
        details={"origin": ORIGIN, **origin},
    )
    await start_stage(db, app_state, run, first, inputs=inputs)
    await refresh_project_status(db, project)
    return run
