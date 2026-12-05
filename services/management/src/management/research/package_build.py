"""The research package of a run as it stands: its members read from durable storage.

The pure parts (manifest, report, figures) live in `research.package`; this module chooses the
members from the run's accepted artifacts and reads their bytes and the researcher's answers.
"""

import json
from typing import Any

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN
from logos_contract.artifacts import StatedLimit
from logos_contract.handoff_decisions import ANSWER_SELECTED
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.infra.file_store import FileStore, safe_filename
from management.research.admission import run_language
from management.research.case import run_posture
from management.research.models import ResearchRun, RunArtifact, StageDecision, StageRun
from management.research.package import (
    OBJECT_ROLES,
    RECORDS,
    RESULT,
    STORY,
    erp,
    exploratory_label_missing,
    manifest,
)
from management.research.package.common import EXPLORATORY_LABEL
from management.research.package.erp_sections import Handoff
from management.research.project_record import run_premises
from management.research.seal import latest_seal

EXECUTION_STAGE = "execution"
#: The only kinds of file a package holds: computed results and words. A table of rows is never
#: one of them, whatever a stage stored under the run.
MEMBER_SUFFIXES = (".json", ".md")
REPORT_SCHEMAS = (RECORDS, STORY)
#: The documents an earlier accepted stage wrote that the package carries as they are: the design
#: stage's plan as written and the dataset stage's data card. Each is the newest accepted one.
DOCUMENT_SCHEMAS = (EXPERIMENT_DESIGN_EXP_PLAN, "dataset.data_card_markdown/v1")


def member_path(artifact: RunArtifact) -> str:
    if artifact.schema_id in OBJECT_ROLES:
        return f"objects/{artifact.schema_id.replace('/', '.')}.json"
    return f"files/{safe_filename(artifact.filename, 'file')}"


async def _stage_artifacts(
    db: AsyncSession, run: ResearchRun
) -> list[tuple[RunArtifact, StageRun]]:
    """Every artifact of an accepted or superseded stage run of the run, oldest first."""
    rows = (
        await db.execute(
            select(RunArtifact, StageRun)
            .join(StageRun, StageRun.id == RunArtifact.stage_run_id)
            .where(RunArtifact.run_id == run.id, StageRun.status.in_(("ACCEPTED", "SUPERSEDED")))
            .order_by(
                StageRun.iteration, StageRun.created_at, RunArtifact.version, RunArtifact.created_at
            )
        )
    ).all()
    return [(artifact, stage) for artifact, stage in rows]


def _delivered(rows: list[tuple[RunArtifact, StageRun]]) -> StageRun | None:
    """The Execution stage run whose result package the run's package stands on when the newest
    accepted Execution run holds none: the newest run, accepted or superseded, that does. None
    when the newest accepted Execution run holds one (or none holds one), so the package is the
    accepted work as it stands."""
    execution: dict[Any, StageRun] = {}
    holding: set[Any] = set()
    for artifact, stage in rows:
        if stage.stage_key != EXECUTION_STAGE:
            continue
        execution[stage.id] = stage
        if artifact.schema_id == RESULT:
            holding.add(stage.id)
    accepted = [s for s in execution.values() if s.status == "ACCEPTED"]
    if accepted and accepted[-1].id in holding:
        return None
    delivered = [s for s in execution.values() if s.id in holding]
    return delivered[-1] if delivered else None


async def newest_accepted(db: AsyncSession, run: ResearchRun) -> list[tuple[RunArtifact, StageRun]]:
    """The artifacts the run's package is read from, oldest first: those of the accepted stage
    runs. A send-back supersedes the stages it redoes, and a later round may end with no result
    package; the package then stays the last one delivered, with the stage runs it was made from
    (accepted or superseded) up to that round, until a newer package exists."""
    found = await _stage_artifacts(db, run)
    held = _delivered(found)
    if held is None:
        return [(a, s) for a, s in found if s.status == "ACCEPTED"]
    return [(a, s) for a, s in found if s.iteration <= held.iteration]


async def delivered_iteration(db: AsyncSession, run: ResearchRun) -> int | None:
    """The iteration the run's package stands on when it is the last one delivered, and None when
    it is the accepted work as it stands: the answers and premises it is read under stop there."""
    held = _delivered(await _stage_artifacts(db, run))
    return None if held is None else held.iteration


async def later_rounds_limit(db: AsyncSession, run: ResearchRun) -> dict[str, Any] | None:
    """The stated limit of a package that is the last one delivered while later rounds of the run
    handed over none: which stage runs came after it and how each ended. None when the package is
    the newest work of the run."""
    found = await _stage_artifacts(db, run)
    held = _delivered(found)
    if held is None:
        return None
    later = (
        await db.scalars(
            select(StageRun)
            .where(StageRun.research_run_id == run.id, StageRun.iteration > held.iteration)
            .order_by(StageRun.iteration, StageRun.created_at)
        )
    ).all()
    ended = ", ".join(f"{s.stage_key} (iteration {s.iteration}, {s.status})" for s in later)
    return StatedLimit(
        stage=EXECUTION_STAGE,
        item="later_rounds_without_package",
        label="A newer result package",
        reason=(
            f"This package is the last one delivered, by the Execution stage of iteration "
            f"{held.iteration}. Later work of the run handed over no result package"
            + (f": {ended}." if ended else ".")
            + " What the later rounds explored or found is not in it."
        ),
    ).model_dump(mode="json")


async def build_package(
    db: AsyncSession, store: FileStore, run: ResearchRun, *, release: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, bytes]]:
    """The objects, the file rows and the bytes of every member of the run's package.

    The members are the newest accepted object of each schema, the documents of
    ``DOCUMENT_SCHEMAS`` and the report files of the accepted Execution stage; nothing else of
    the run, and never a dataset. With `release` the
    transaction ends before the files are read; without it the caller's locks stay held."""
    found = await newest_accepted(db, run)
    execution = [s for _, s in found if s.stage_key == EXECUTION_STAGE]
    if not execution:
        raise APIError(
            404, "NOT_FOUND", "The research package is not there: Execution is not accepted"
        )
    last_execution = execution[-1].id
    chosen: dict[str, RunArtifact] = {}
    for artifact, stage in found:
        if artifact.schema_id in OBJECT_ROLES or artifact.schema_id in DOCUMENT_SCHEMAS:
            chosen[artifact.schema_id] = artifact
        elif stage.id == last_execution and (
            artifact.schema_id in REPORT_SCHEMAS or artifact.filename.endswith(".md")
        ):
            chosen[artifact.filename] = artifact
    members = {
        member_path(a): a
        for a in chosen.values()
        if a.filename.endswith(MEMBER_SUFFIXES) and await store.exists(a.storage_key)
    }
    if release:
        # End the transaction now so reading the files does not hold a database connection.
        await db.commit()
    blobs: dict[str, bytes] = {}
    for path, artifact in members.items():
        blobs[path] = b"".join([chunk async for chunk in store.open(artifact.storage_key)])
    objects = {
        a.schema_id: json.loads(blobs[path])
        for path, a in members.items()
        if a.schema_id in OBJECT_ROLES
    }
    files = [
        {
            "path": path,
            "schema": a.schema_id,
            "sha256": a.sha256,
            "size_bytes": a.size_bytes,
            "media_type": a.content_type,
        }
        for path, a in members.items()
    ]
    return objects, files, blobs


async def stage_stories(db: AsyncSession, store: FileStore, run: ResearchRun) -> dict[str, Any]:
    """The story of each accepted stage of the run, by stage key, in the order of the stages; the
    newest of a stage counts. The transaction ends before the files are read."""
    chosen: dict[str, RunArtifact] = {}
    for artifact, stage in await newest_accepted(db, run):
        if artifact.schema_id == STORY:
            chosen[stage.stage_key] = artifact
    held = {k: a for k, a in chosen.items() if await store.exists(a.storage_key)}
    await db.commit()
    return {
        stage: json.loads(b"".join([chunk async for chunk in store.open(a.storage_key)]))
        for stage, a in held.items()
    }


#: A stage run in one of these has not handed its work over.
WORKING_STATUSES = ("PENDING", "RUNNING", "COMPLETED")


async def erp_run(db: AsyncSession, store: FileStore, run: ResearchRun) -> erp.Run:
    """What the experiment result package is built from: the objects of every accepted and
    superseded stage run, oldest first, and the stages still working. It reads before Execution
    is accepted. The transaction ends before the files are read."""
    said = await answered(db, run)
    limits = await stated_limits(db, run)
    language = await run_language(db, run)
    newest: dict[str, str] = {}
    for stage in await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration, StageRun.created_at)
    ):
        newest[stage.stage_key] = stage.status
    rows = [
        (a, s)
        for a, s in await _stage_artifacts(db, run)
        if (a.schema_id in OBJECT_ROLES or a.schema_id == STORY)
        and a.filename.endswith(MEMBER_SUFFIXES)
        and await store.exists(a.storage_key)
    ]
    if not rows:
        raise APIError(404, "NOT_FOUND", "No stage of this run has handed over its work")
    await db.commit()
    handoffs: dict[Any, tuple[StageRun, dict[str, Any]]] = {}
    stories: dict[str, Any] = {}
    raw: dict[str, bytes] = {}
    for artifact, stage in rows:
        body = b"".join([chunk async for chunk in store.open(artifact.storage_key)])
        held = handoffs.setdefault(stage.id, (stage, {}))[1]
        accepted = stage.status == "ACCEPTED"
        if artifact.schema_id == STORY:
            if accepted:
                stories[stage.stage_key] = json.loads(body)
            continue
        held[artifact.schema_id] = json.loads(body)
        if accepted:
            raw[artifact.schema_id] = body
    return erp.Run(
        handoffs=[
            Handoff(stage.stage_key, stage.iteration, stage.status == "ACCEPTED", objects)
            for stage, objects in handoffs.values()
        ],
        working=[key for key, status in newest.items() if status in WORKING_STATUSES],
        language=language,
        label=EXPLORATORY_LABEL if run_posture(run) == "exploratory" else None,
        stories=stories,
        raw=raw,
        limits=limits,
        **said,
    )


def _answer_words(payload: dict[str, Any]) -> str | None:
    """What an answer said: its text or chosen option, then the word it gave each named field."""
    said = payload.get("text") or payload.get("option_id") or payload.get("note")
    params = payload.get("params")
    given = (
        [f"{k}={v.strip()}" for k, v in params.items() if isinstance(v, str) and v.strip()]
        if isinstance(params, dict)
        else []
    )
    parts = [said.strip()] if isinstance(said, str) and said.strip() else []
    return ", ".join([*parts, *given]) or None


async def run_answers(
    db: AsyncSession, run: ResearchRun, *, through_iteration: int | None = None
) -> list[dict[str, Any]]:
    """The decisions and answers given on the run's stages, oldest first, as plain rows for the
    report's table of who decided what. The Platform records who gave each (the researcher, the AI
    PI or the system) and nothing finer. With ``through_iteration``, only those given on stages of
    that iteration or earlier."""
    query = (
        select(StageDecision, StageRun)
        .join(StageRun, StageRun.id == StageDecision.stage_run_id)
        .where(StageRun.research_run_id == run.id, StageDecision.status == "applied")
        .order_by(StageDecision.decided_at)
    )
    if through_iteration is not None:
        query = query.where(StageRun.iteration <= through_iteration)
    rows = (await db.execute(query)).all()
    return [
        {
            "stage": stage.stage_key,
            "action": decision.action,
            "actor": decision.actor,
            "at": decision.decided_at.isoformat() if decision.decided_at else None,
            "topic": (decision.payload or {}).get("topic"),
            "question": (decision.payload or {}).get("question"),
            "answer": _answer_words(decision.payload or {}),
            "reason": decision.reason,
            "selection": (decision.payload or {}).get(ANSWER_SELECTED),
        }
        for decision, stage in rows
    ]


async def answered(db: AsyncSession, run: ResearchRun) -> dict[str, Any]:
    """What the researcher said that the package reads its findings under: the run's own
    answers and the premises in force on its file (``findings_of``). A package that is the last
    one delivered is read under what was said up to its own iteration, not under later rounds."""
    through = await delivered_iteration(db, run)
    return {
        "answers": await run_answers(db, run, through_iteration=through),
        "premises": await run_premises(db, run, through_iteration=through),
    }


async def stated_limits(db: AsyncSession, run: ResearchRun) -> list[dict[str, Any]]:
    """The limits the newest accepted run of each stage stated for itself, as the stage's
    artifact carries them in its metadata. A row that is not a limit is left out."""
    newest: dict[str, list[Any]] = {}
    for artifact, stage in await newest_accepted(db, run):
        rows = (artifact.artifact_metadata or {}).get("stated_limits")
        if isinstance(rows, list):
            newest[stage.stage_key] = rows
    found: list[dict[str, Any]] = []
    for rows in newest.values():
        for row in rows:
            try:
                found.append(StatedLimit.model_validate(row).model_dump(mode="json"))
            except ValueError:
                continue
    if later := await later_rounds_limit(db, run):
        found.append(later)
    return found


async def seal_is_open(db: AsyncSession, run: ResearchRun) -> bool:
    """True when the run's stored seal holds no confirmatory part: nothing was sealed, so an
    unseal entry opened results that were never held."""
    seal = await latest_seal(db, run)
    return seal is not None and seal.confirmatory is False


async def package_now(db: AsyncSession, store: FileStore, run: ResearchRun):
    """The package of the run now: its objects, its manifest, the bytes of each member and what
    the researcher said. The transaction ends before the files are read."""
    said = await answered(db, run)
    objects, files, blobs = await build_package(db, store, run)
    built = manifest(
        objects,
        files,
        run_mode=run_posture(run),
        limits=await stated_limits(db, run),
        open_seal=await seal_is_open(db, run),
        **said,
    )
    return objects, built, blobs, said


def ensure_labelled(objects, pkg, said) -> None:
    """409 RELEASE_BLOCKED when a package of an exploratory run would leave without its label."""
    if exploratory_label_missing(objects, pkg, **said):
        raise APIError(
            409,
            "RELEASE_BLOCKED",
            "This package comes from an exploratory run and is missing its exploratory label.",
            reason="M07.EXPLORATORY_LABEL_MISSING",
        )
