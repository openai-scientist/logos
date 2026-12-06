"""The sealed envelope: program results the Platform holds for a lock until the engine unseals.

The engine posts each confirmatory and robustness result here, and the commit of the code a
confirm bundle may run. A confirm bundle's own result is put here by the Platform when the
runner finishes the job: the job keeps a receipt, never the result. Nothing reads an entry back
before the unseal, which releases every entry of the lock at once. A ``commit`` entry holds no
number and is no confirmatory result: it never counts toward the last confirmatory time.
"""

import hashlib
from datetime import UTC, datetime

from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    CommitRecord,
    ConfirmFailure,
    EnvelopeEntry,
    EnvelopeReceipt,
    JobResult,
    UnsealRequest,
    UnsealResult,
    result_sha256,
)
from logos_contract.actions import CATALOGUE
from logos_contract.handoff import HANDOFF_SCHEMAS, Lock
from logos_contract.jobs import BundleAsk, input_digest
from sqlalchemy import select

from management.core.errors import APIError
from management.research import partitions
from management.research.case import load
from management.research.jobs.envelope_models import EnvelopeEntryRow, EnvelopeUnseal
from management.research.jobs.models import RunnerJob
from management.research.models import ResearchRun, StageDecision, StageRun
from management.research.seal import latest_artifact, plan_explores, run_split_digest

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
LOCK_SCHEMA = HANDOFF_SCHEMAS[Lock]
DESIGN_ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
#: The entry id of a confirm bundle's result is this plus the entry id of its commit.
CONFIRM_PREFIX = "confirm:"
#: The option of the execution stage's unseal question that opens the results.
APPROVE_OPTION = "approve"
#: What the gate that asks to open the results names as the decision it makes.
UNSEAL_ACTION = CATALOGUE["execution.unseal"].name


def _utc(moment: datetime) -> datetime:
    """The stored time as UTC; SQLite returns it without a zone."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _text(moment: datetime) -> str:
    return _utc(moment).strftime(TIME_FORMAT)


async def lock_run(db, stage: StageRun) -> ResearchRun:
    """The stage run's research run, locked so posts and the unseal of one run take turns."""
    return await db.scalar(
        select(ResearchRun).where(ResearchRun.id == stage.research_run_id).with_for_update()
    )


async def _check_lock(db, app_state, run: ResearchRun, lock_id: str, spec_hash: str) -> None:
    """The lock is the Lock artifact of the run's newest accepted experiment design stage run."""
    design = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.engine_key == DESIGN_ENGINE_KEY,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    if design is not None and await plan_explores(db, app_state, design):
        # An exploration round wrote no seal: no result is held and nothing is unsealed for it.
        raise APIError(
            409,
            "LOCK_UNKNOWN",
            "The newest accepted experiment design is an exploration round and holds no lock. "
            "Lock the confirming plan and accept it first.",
        )
    artifact = await latest_artifact(db, design, LOCK_SCHEMA) if design is not None else None
    lock = None
    if artifact is not None:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        try:
            lock = Lock.model_validate_json(body)
        except ValueError:  # pydantic's ValidationError is a ValueError
            lock = None
    if lock is None or lock.id != lock_id or lock.spec_hash != spec_hash:
        raise APIError(
            409,
            "LOCK_UNKNOWN",
            "No accepted experiment design of this run has a lock with this id and spec hash. "
            "Lock the plan and accept the experiment design stage, then send the lock's own "
            "id and spec_hash.",
        )


def _entry_of(row: EnvelopeEntryRow) -> EnvelopeEntry:
    return EnvelopeEntry(
        lock_id=row.lock_id,
        spec_hash=row.spec_hash,
        entry_id=row.entry_id,
        kind=row.kind,  # type: ignore[arg-type]  # stored from a validated Literal
        job_id=row.job_id,
        finished_at=row.finished_at,
        result=row.result,
        result_sha256=row.result_sha256,
    )


async def _unsealed(db, run: ResearchRun, lock_id: str) -> EnvelopeUnseal | None:
    return await db.scalar(
        select(EnvelopeUnseal).where(
            EnvelopeUnseal.research_run_id == run.id, EnvelopeUnseal.lock_id == lock_id
        )
    )


async def _rows(db, run: ResearchRun, lock_id: str) -> list[EnvelopeEntryRow]:
    return list(
        await db.scalars(
            select(EnvelopeEntryRow)
            .where(EnvelopeEntryRow.research_run_id == run.id, EnvelopeEntryRow.lock_id == lock_id)
            .order_by(EnvelopeEntryRow.received_at, EnvelopeEntryRow.entry_id)
        )
    )


async def post_entry(db, app_state, run: ResearchRun, body: EnvelopeEntry) -> EnvelopeReceipt:
    await _check_lock(db, app_state, run, body.lock_id, body.spec_hash)
    if body.kind == "commit":
        try:
            CommitRecord.model_validate(body.result)
        except ValueError:
            raise APIError(
                422,
                "COMMIT_INVALID",
                "A commit entry's result holds the node_id and the code_sha256 and nothing else.",
            ) from None
    existing = await db.scalar(
        select(EnvelopeEntryRow).where(
            EnvelopeEntryRow.research_run_id == run.id,
            EnvelopeEntryRow.lock_id == body.lock_id,
            EnvelopeEntryRow.entry_id == body.entry_id,
        )
    )
    if existing is not None:
        if existing.result_sha256 != body.result_sha256:
            raise APIError(
                409,
                "ENVELOPE_ENTRY_CONFLICT",
                f"The envelope already holds a different result for {body.entry_id}. "
                "A posted result never changes; do not post it again with other content.",
            )
        return EnvelopeReceipt(entry_id=existing.entry_id, received_at=_text(existing.received_at))
    if await _unsealed(db, run, body.lock_id) is not None:
        raise APIError(
            409,
            "ENVELOPE_CLOSED",
            "The results of this lock were already unsealed. "
            "Post no new result; work from the released results.",
        )
    if body.kind == "commit":
        held = [row for row in await _rows(db, run, body.lock_id) if row.kind == "commit"]
        if len(held) >= app_state.settings.envelope_max_commits:
            raise APIError(
                409,
                "COMMIT_CAP",
                "This lock already holds the most commits the Platform takes. Confirm one of "
                "them, or accept that the search ends with the commits already made.",
            )
    row = EnvelopeEntryRow(
        research_run_id=run.id,
        lock_id=body.lock_id,
        entry_id=body.entry_id,
        spec_hash=body.spec_hash,
        kind=body.kind,
        job_id=body.job_id,
        finished_at=body.finished_at,
        result=body.result,
        result_sha256=body.result_sha256,
        received_at=datetime.now(UTC),
    )
    db.add(row)
    await db.flush()
    return EnvelopeReceipt(entry_id=row.entry_id, received_at=_text(row.received_at))


async def _commits(
    db,
    app_state,
    run: ResearchRun,
    code_sha256: str,
    input_sha256: str | None = None,
    *,
    any_input: bool = False,
) -> list[EnvelopeEntryRow]:
    """The commit entries of the run for this code and the input it is handed, oldest first, whose
    lock is still the run's current lock. A commit that names no input is for the stored columns,
    which is the input of a bundle with no input specification (``input_sha256`` None)."""
    rows = list(
        await db.scalars(
            select(EnvelopeEntryRow)
            .where(EnvelopeEntryRow.research_run_id == run.id, EnvelopeEntryRow.kind == "commit")
            .order_by(EnvelopeEntryRow.received_at, EnvelopeEntryRow.entry_id)
        )
    )
    found = []
    for row in rows:
        if row.result.get("code_sha256") != code_sha256:
            continue
        if not any_input and row.result.get("input_sha256") != input_sha256:
            continue
        try:
            await _check_lock(db, app_state, run, row.lock_id, row.spec_hash)
        except APIError:
            continue
        found.append(row)
    return found


async def _confirm_jobs(
    db, run: ResearchRun, commit_sha256: str, input_sha256: str | None = None
) -> int:
    """How many confirm bundles the run asked for under this commit (this code with this input),
    finished or not."""
    jobs = await db.scalars(
        select(RunnerJob.request)
        .join(StageRun, StageRun.id == RunnerJob.stage_run_id)
        .where(StageRun.research_run_id == run.id, RunnerJob.kind == "bundle")
    )
    return sum(
        1
        for request in jobs
        if (request.get("bundle") or {}).get("purpose") == "confirm"
        and request["bundle"].get("commit_sha256") == commit_sha256
        and input_digest(BundleAsk.model_validate(request["bundle"])) == input_sha256
    )


async def commit_for_confirm(
    db, app_state, run: ResearchRun, code: str, input_sha256: str | None = None
) -> str:
    """The SHA-256 a confirm bundle of ``code`` may run under: a commit entry of the run's
    current lock holds it with the input the bundle is handed (``input_digest``), no confirm was
    asked for it yet, and the lock is not unsealed. A confirm reads the confirmation rows once per
    commit and never unseals."""
    code_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
    commits = await _commits(db, app_state, run, code_sha256, input_sha256)
    if not commits and await _commits(db, app_state, run, code_sha256, any_input=True):
        raise APIError(
            409,
            "INPUT_MISMATCH",
            "A commit of this run's current lock names this code with another input "
            "specification. Send the code with the input the commit names.",
        )
    if not commits:
        raise APIError(
            409,
            "COMMIT_REQUIRED",
            "No commit of this run's current lock names this code. Post a commit entry for the "
            "code's SHA-256, then send exactly that code.",
        )
    if await _unsealed(db, run, commits[0].lock_id) is not None:
        raise APIError(
            409,
            "ENVELOPE_CLOSED",
            "The results of this lock were already unsealed. A confirm bundle runs before it.",
        )
    if await _confirm_jobs(db, run, code_sha256, input_sha256) >= len(commits):
        raise APIError(
            409,
            "CONFIRM_SPENT",
            "A confirm bundle was already asked for this commit. A commit is confirmed once.",
        )
    # the partition ledger spans runs: rows another run opened after this lock was sealed confirm
    # nothing, whatever the commit says
    dataset = load(run).dataset
    if dataset is not None and (
        spent := await partitions.spent_part(
            db, run, snapshot_sha256=dataset.snapshot_sha256, own=True
        )
    ):
        raise spent.error()
    return code_sha256


def is_confirm(request: dict) -> bool:
    """Whether a stored job request is a confirm bundle."""
    return request.get("kind") == "bundle" and request["bundle"].get("purpose") == "confirm"


#: The closed word a runner's reason for no result becomes in the poll of a confirm job.
_FAILURE_OF = {
    "error": "code_error",
    "undeclared_column": "code_error",
    "timeout": "timeout",
    "not_converged": "not_converged",
    "separation": "not_converged",
    "bundle_mismatch": "mismatch",
    "split_mismatch": "mismatch",
    "snapshot_changed": "mismatch",
    "sandbox_unavailable": "unavailable",
}


def confirm_failure(result: JobResult) -> ConfirmFailure | None:
    """Why a confirm gave no result, as a word of a closed list; none when it did."""
    if result.status == "done":
        return None
    if result.status == "snapshot_changed":
        return "mismatch"
    if result.status == "failed_technical":
        return "firewall" if (result.error or "").endswith(" in firewall") else "other"
    return _FAILURE_OF.get(result.not_computed or "", "other")


async def hold_confirm(db, app_state, job: RunnerJob, result: JobResult) -> EnvelopeReceipt:
    """Put a confirm bundle's result into the envelope, as the confirmatory entry of the oldest
    commit that has none, and return the receipt the job keeps instead of the result."""
    stage = await db.get(StageRun, job.stage_run_id)
    run = await lock_run(db, stage)
    code_sha256 = job.request["bundle"]["commit_sha256"]
    commits = await _commits(
        db,
        app_state,
        run,
        code_sha256,
        input_digest(BundleAsk.model_validate(job.request["bundle"])),
    )
    held = set(
        await db.scalars(
            select(EnvelopeEntryRow.entry_id).where(
                EnvelopeEntryRow.research_run_id == run.id,
                EnvelopeEntryRow.entry_id.like(f"{CONFIRM_PREFIX}%"),
            )
        )
    )
    free = [row for row in commits if CONFIRM_PREFIX + row.entry_id not in held]
    if not free:
        raise APIError(409, "CONFIRM_SPENT", "Every commit for this code already has its confirm.")
    commit = free[0]
    sealed = result.model_dump(mode="json", by_alias=True)
    return await post_entry(
        db,
        app_state,
        run,
        EnvelopeEntry(
            lock_id=commit.lock_id,
            spec_hash=commit.spec_hash,
            entry_id=CONFIRM_PREFIX + commit.entry_id,
            kind="confirmatory",
            job_id=str(job.id),
            finished_at=datetime.now(UTC).strftime(TIME_FORMAT),
            result=sealed,
            result_sha256=result_sha256(sealed),
        ),
    )


def _released(unseal: EnvelopeUnseal, rows: list[EnvelopeEntryRow]) -> UnsealResult:
    return UnsealResult(
        lock_id=unseal.lock_id,
        unsealed_at=_text(unseal.unsealed_at),
        last_confirmatory_at=_text(unseal.last_confirmatory_at),
        approved_by=unseal.approved_by,  # type: ignore[arg-type]  # stored from a validated Literal
        entries=[_entry_of(row) for row in rows],
    )


async def _check_approval(db, stage: StageRun, body: UnsealRequest) -> None:
    """The unseal is the researcher's act (S4): it needs the unseal question gate of this stage
    run (the gate that names ``execution.unseal`` as what it decides) that a signed-in person
    answered with the approving option. An approval of another gate, or an automatic one, is
    never taken."""
    decision = None
    if body.approved_by == "user" and body.approval_gate_id:
        decision = await db.scalar(
            select(StageDecision).where(
                StageDecision.stage_run_id == stage.id,
                StageDecision.gate_id == body.approval_gate_id,
                StageDecision.actor == "user",
                StageDecision.decided_by_user_id.is_not(None),
            )
        )
    if (
        decision is None
        or decision.payload.get("gate_action") != UNSEAL_ACTION
        or decision.payload.get("option_id") != APPROVE_OPTION
    ):
        raise APIError(
            409,
            "UNSEAL_NOT_APPROVED",
            "The results are opened only after the researcher approves it. Ask the researcher, "
            "then send the unseal with the gate they answered.",
        )
    # the approval covers the lock and the results the researcher was shown, no others
    if decision.payload.get("shown_lock_id") != body.lock_id or decision.payload.get(
        "shown_entry_ids"
    ) != sorted(set(body.entry_ids)):
        raise APIError(
            409,
            "UNSEAL_NOT_APPROVED",
            "The researcher approved a different set of results than this unseal opens. Ask "
            "again with the lock and the results to be released, then send the new gate.",
        )


async def unseal(
    db, app_state, run: ResearchRun, body: UnsealRequest, stage: StageRun
) -> UnsealResult:
    await _check_lock(db, app_state, run, body.lock_id, body.spec_hash)
    rows = await _rows(db, run, body.lock_id)
    done = await _unsealed(db, run, body.lock_id)
    if done is not None:
        return _released(done, rows)
    held = {row.entry_id for row in rows}
    asked = set(body.entry_ids)
    if absent := sorted(asked - held):
        raise APIError(
            409,
            "ENTRIES_MISSING",
            "The envelope has no result for: " + ", ".join(absent) + ". "
            "Post every result, then ask again.",
        )
    # A commit holds no value, so leaving it unnamed hides nothing; every other entry, the
    # Platform's own confirm results included, must be named.
    owed = {row.entry_id for row in rows if row.kind != "commit"}
    if left_out := sorted(owed - asked):
        raise APIError(
            409,
            "ENTRIES_LEFT_OUT",
            "The envelope holds results the request does not name: " + ", ".join(left_out) + ". "
            "Every result of the lock is released at once; name all of them.",
            detail={"missing_entry_ids": left_out},
        )
    confirmatory = [row for row in rows if row.kind == "confirmatory"]
    if not confirmatory:
        raise APIError(
            409,
            "ENTRIES_MISSING",
            "The envelope has no confirmatory result. Post the confirmatory results, "
            "then ask again.",
        )
    await _check_approval(db, stage, body)
    last = max(_utc(row.received_at) for row in confirmatory)
    now = datetime.now(UTC)
    if now <= last:
        raise APIError(
            409,
            "UNSEAL_TOO_EARLY",
            "The unseal request is not later than the last confirmatory result. Ask again.",
        )
    record = EnvelopeUnseal(
        research_run_id=run.id,
        lock_id=body.lock_id,
        unsealed_at=now,
        last_confirmatory_at=last,
        approved_by=body.approved_by,
    )
    db.add(record)
    await db.flush()
    # the confirmation rows are no longer unseen: later locks see it in the partition ledger
    if (dataset := load(run).dataset) is not None:
        await partitions.append(
            db,
            run,
            part=partitions.CONFIRMATION,
            state="unsealed",
            snapshot_sha256=dataset.snapshot_sha256,
            rows=await run_split_digest(db, app_state, run) or partitions.UNKNOWN_ROWS,
        )
    return _released(record, rows)
