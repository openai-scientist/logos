"""The project record: what code writes, and the note a model may add.

Code appends a record at the end of each stage run (any status) and at each decision and answer.
`backfill_project` writes the records of stored runs that have none; every writer names its fact
with a `dedupe_key`, so writing it again adds nothing. A record holds ids, words and references:
the writers copy named fields and never an estimate, an interval or a p value."""

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from logos_contract import (
    EVIDENCE_RECORDS,
    EXPERIMENT_DESIGN_DECISIONS,
    EXPERIMENT_DESIGN_EXP_PLAN,
    HYPOTHESIS_HYPOTHESES,
    EvidenceRecords,
)
from logos_contract import note_refusal as contract_note_refusal
from logos_contract.artifacts import (
    PROJECT_VIEWS,
    HypothesesArtifact,
    KeptAnswer,
    ProjectRequest,
    SettledPremise,
    carried_from,
)
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
)
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    CODE_ADDED_SUFFIX,
    COLUMN_TIME,
    QUESTION_COLUMN,
    Decision,
)
from pydantic import ValidationError
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.research.jobs.models import ResearchSeal
from management.research.jobs.scan_rules import SCANNING_ENGINES
from management.research.models import (
    PiNote,
    ProjectRecord,
    ResearchRun,
    RunArtifact,
    StageDecision,
    StageRun,
)
from management.research.next_research import Proposal, build_proposals
from management.research.pi.findings import ReviewUnreadable, latest_review
from management.research.project_views import (
    EXPOSURE_SCAN,
    EXPOSURE_SCREEN,
    SETTLED_KINDS,
    SUBGROUP_SCAN,
    EarlierTry,
    is_code_added_set,
    is_standing_covariate,
    settled_premises,
)

logger = logging.getLogger(__name__)

#: Stage run states in which a stage run has ended its work (an accepted or superseded run ended
#: before; its new state is a new outcome).
ENDED = ("COMPLETED", "ACCEPTED", "FAILED", "STOPPED", "SUPERSEDED")
#: Stage runs whose artifacts hold tests.
TESTING_ENGINES = ("execution",)
_SOURCE_OF_ACTOR = {"user": "researcher", "pi": "model", "system": "code"}
#: The stage whose accepted plan names the rivals and the margins.
PLAN_ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
PLAN_SCHEMA = HANDOFF_SCHEMAS[AnalysisPlan]


class NoteRefused(ValueError):
    """A note that fails the validator. The message tells the writer what to change."""


def snapshot_of(run: ResearchRun) -> str | None:
    """The sha256 of the dataset file the run's case names; None before a dataset is accepted."""
    block = (run.research_case or {}).get("dataset") or {}
    value = block.get("snapshot_sha256")
    return value if isinstance(value, str) else None


def _utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _record(run: ResearchRun, kind: str, payload: dict[str, Any], **fields: Any) -> ProjectRecord:
    observed = _utc(fields.pop("observed_at", None))
    return ProjectRecord(
        id=uuid4(),
        project_id=run.project_id,
        run_id=run.id,
        kind=kind,
        observed_at=observed,
        recorded_at=datetime.now(UTC),
        payload={k: v for k, v in payload.items() if v is not None},
        **fields,
    )


async def _exists(db, key: str) -> bool:
    return (
        await db.scalar(select(ProjectRecord.id).where(ProjectRecord.dedupe_key == key)) is not None
    )


async def _add(db, record: ProjectRecord) -> bool:
    """Add the record unless its fact is written already."""
    if record.dedupe_key is not None and await _exists(db, record.dedupe_key):
        return False
    db.add(record)
    return True


async def _artifact_metadata(db, stage: StageRun) -> dict[str, Any]:
    published = (stage.config_snapshot or {}).get("published_artifact_id")
    artifact = await db.get(RunArtifact, UUID(published)) if published else None
    return artifact.artifact_metadata if artifact is not None else {}


def _words(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


async def record_stage_end(db, run: ResearchRun, stage: StageRun) -> None:
    """The outcome of a stage run in its present state: its status and gaps, or why it failed. A
    later state (accepted, superseded) is a new record that names the older one."""
    if stage.status not in ENDED:
        return
    key = f"stage:{stage.id}:{stage.status}"
    if await _exists(db, key):
        return
    meta = await _artifact_metadata(db, stage)
    failure = (stage.failure or {}).get("message")
    earlier = await db.scalar(
        select(ProjectRecord.id)
        .where(
            ProjectRecord.stage_run_id == stage.id,
            ProjectRecord.kind == "stage_outcome",
        )
        .order_by(ProjectRecord.observed_at.desc(), ProjectRecord.recorded_at.desc())
        .limit(1)
    )
    db.add(
        _record(
            run,
            "stage_outcome",
            {
                "stage_key": stage.stage_key,
                "engine_key": stage.engine_key,
                "status": stage.status,
                "gaps": _words(meta.get("gaps")),
                "text": failure if isinstance(failure, str) else None,
            },
            stage_run_id=stage.id,
            snapshot_sha256=snapshot_of(run),
            observed_at=stage.finished_at or stage.updated_at,
            supersedes=earlier,
            dedupe_key=key,
        )
    )


def _rows_of(evidence_rows: str | None) -> tuple[str, str | None]:
    """The kind of rows and the split digest an evidence-rows value names."""
    parts = (evidence_rows or "").split(":")
    return (parts[0] or "other", parts[2] if len(parts) >= 3 else None)


async def _body(app_state, artifact: RunArtifact | None) -> bytes | None:
    if artifact is None:
        return None
    return b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])


async def _latest(db, stage: StageRun, schema_id: str) -> RunArtifact | None:
    return await db.scalar(
        select(RunArtifact)
        .where(RunArtifact.stage_run_id == stage.id, RunArtifact.schema_id == schema_id)
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )


async def _seal_rows(db, run: ResearchRun) -> tuple[str | None, str | None]:
    seal = await db.scalar(
        select(ResearchSeal)
        .where(ResearchSeal.research_run_id == run.id)
        .order_by(ResearchSeal.created_at.desc())
        .limit(1)
    )
    if seal is None:
        return snapshot_of(run), None
    return seal.snapshot_sha256, seal.split_mask_sha256


async def _record_scans(db, app_state, run: ResearchRun, stage: StageRun) -> None:
    """One `test` record for each scan of the exploration rows that the stage's primary artifact
    lists: its operation, the rows and the pairs it tested, never an estimate. A scan that a run
    repeats with the same arguments on the same rows is one procedure, so it is written once for
    the project."""
    snapshot = snapshot_of(run)
    if snapshot is None:
        return
    try:
        artifact = HypothesesArtifact.model_validate_json(
            await _body(app_state, await _latest(db, stage, HYPOTHESIS_HYPOTHESES)) or b""
        )
    except (OSError, ValueError, ValidationError):
        return
    for scan in artifact.exploration_scans:
        if scan.pairs_tested < 1:
            continue
        fact = f"{run.project_id}:{snapshot}:{scan.rows_digest}:{scan.op}:{scan.args_digest}"
        await _add(
            db,
            _record(
                run,
                "test",
                {"stage_key": stage.stage_key, "test_kind": scan.op, "count": scan.pairs_tested},
                stage_run_id=stage.id,
                snapshot_sha256=snapshot,
                rows=scan.rows_digest,
                observed_at=stage.finished_at,
                dedupe_key=f"scan-read:{hashlib.sha256(fact.encode()).hexdigest()}",
            ),
        )


async def record_stage_tests(db, app_state, run: ResearchRun, stage: StageRun) -> None:
    """The tests, the assumptions and the review findings of a stage run that has published.

    A test is one judged row of the stage's evidence records, with its verdict word and grade but
    no number, and one subgroup scan of its tried ledger, with the names it scanned."""
    if stage.status not in ("COMPLETED", "ACCEPTED", "SUPERSEDED"):
        return
    snapshot, mask = await _seal_rows(db, run)
    for index, text in enumerate(_words(_texts(await _artifact_metadata(db, stage)))):
        await _add(
            db,
            _record(
                run,
                "assumption",
                {"stage_key": stage.stage_key, "text": text},
                stage_run_id=stage.id,
                snapshot_sha256=snapshot,
                observed_at=stage.finished_at,
                dedupe_key=f"assumption:{stage.id}:{index}",
            ),
        )
    try:
        review = await latest_review(db, app_state, stage)
    except ReviewUnreadable:
        review = None
    for finding in review.findings if review else []:
        await _add(
            db,
            _record(
                run,
                "finding",
                {
                    "stage_key": stage.stage_key,
                    "finding_kind": finding.category.value,
                    "status": finding.severity.value,
                },
                stage_run_id=stage.id,
                snapshot_sha256=snapshot,
                observed_at=stage.finished_at,
                dedupe_key=f"finding:{stage.id}:{review.round}:{finding.finding_id}",
            ),
        )
    if stage.engine_key in SCANNING_ENGINES:
        await _record_scans(db, app_state, run, stage)
    if stage.engine_key not in TESTING_ENGINES:
        return
    try:
        records = EvidenceRecords.model_validate_json(
            await _body(app_state, await _latest(db, stage, EVIDENCE_RECORDS)) or b""
        )
    except (OSError, ValueError, ValidationError):
        records = None
    for r in records.records if records else []:
        kind, digest = _rows_of(r.evidence_rows)
        await _add(
            db,
            _record(
                run,
                "test",
                {
                    "stage_key": stage.stage_key,
                    "test_kind": kind,
                    "verdict": r.verdict,
                    "grade": r.grade,
                    "role": r.role,
                    "analysis_id": r.analysis_id,
                },
                stage_run_id=stage.id,
                claim_key=r.claim_key,
                claim_scope=r.claim_scope,
                hypothesis_ids=list(r.hypothesis_ids),
                snapshot_sha256=snapshot,
                rows=digest,
                observed_at=stage.finished_at,
                dedupe_key=f"test:{stage.id}:{r.record_id}",
            ),
        )
    try:
        bundle = EvidenceBundle.model_validate_json(
            await _body(app_state, await _latest(db, stage, HANDOFF_SCHEMAS[EvidenceBundle])) or b""
        )
    except (OSError, ValueError, ValidationError):
        bundle = None
    # the later stages ask for these tests by the lock's split digest, so a scan or a screen is
    # keyed by it; a bundle without one keeps the seal's digest
    lock = (bundle.replication_package.get("lock") if bundle else None) or {}
    mask = lock.get("split_digest") or mask
    scans = [
        e for e in (bundle.tried_ledger if bundle else []) if e.get("procedure") == SUBGROUP_SCAN
    ]
    for index, entry in enumerate(scans):
        arguments = entry.get("arguments") or {}
        hypothesis = arguments.get("hypothesis_id")
        await _add(
            db,
            _record(
                run,
                "test",
                {
                    "stage_key": stage.stage_key,
                    "test_kind": SUBGROUP_SCAN,
                    "subgroups": _words(arguments.get("modifiers")),
                    "count": 1,
                },
                stage_run_id=stage.id,
                hypothesis_ids=[hypothesis] if isinstance(hypothesis, str) else [],
                snapshot_sha256=snapshot,
                rows=mask,
                observed_at=stage.finished_at,
                dedupe_key=f"scan:{stage.id}:{index}",
            ),
        )
    for entry in bundle.diagnostics if bundle else []:
        tests = entry.get("tests")
        if entry.get("kind") == EXPOSURE_SCREEN and isinstance(tests, int) and tests:
            await _add(
                db,
                _record(
                    run,
                    "test",
                    {"stage_key": stage.stage_key, "test_kind": EXPOSURE_SCAN, "count": tests},
                    stage_run_id=stage.id,
                    snapshot_sha256=snapshot,
                    rows=mask,
                    observed_at=stage.finished_at,
                    dedupe_key=f"screen:{stage.id}",
                ),
            )


async def _accepted_stages(db, run: ResearchRun) -> list[StageRun]:
    """The newest accepted stage run of each stage of the run."""
    rows = await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id == run.id, StageRun.status == "ACCEPTED")
        .order_by(StageRun.created_at, StageRun.id)
    )
    return list({stage.stage_key: stage for stage in rows.all()}.values())


async def run_proposals(db, app_state, run: ResearchRun) -> list[Proposal]:
    """The next research list of a closed run, from the bundle of its accepted execution stage and
    the signals its accepted stages left unresolved. An unreadable bundle gives no verdict or
    candidate proposal."""
    # stage_runs imports this module, and signal_loops imports stage_runs
    from management.research.signal_loops import unresolved_signals  # noqa: PLC0415

    stages = await _accepted_stages(db, run)
    testing = [s for s in stages if s.engine_key in TESTING_ENGINES]
    bundle = None
    if testing:
        artifact = await _latest(db, testing[-1], HANDOFF_SCHEMAS[EvidenceBundle])
        try:
            bundle = EvidenceBundle.model_validate_json(await _body(app_state, artifact) or b"")
        except (OSError, ValueError, ValidationError):
            bundle = None
    signals = [s for stage in stages for s in await unresolved_signals(db, stage)]
    return build_proposals(bundle, signals)


async def record_run_close(db, app_state, run: ResearchRun) -> None:
    """The next research list of a closed run: one `proposal` record per item, in code order, on
    the stage run that closed it."""
    if run.status != "completed":
        return
    stages = await _accepted_stages(db, run)
    if not stages:
        return
    closing = max(stages, key=lambda s: (_utc(s.finished_at or s.updated_at), str(s.id)))
    for index, proposal in enumerate(await run_proposals(db, app_state, run)):
        await _add(
            db,
            _record(
                run,
                "proposal",
                {
                    "text": proposal.text,
                    "status": "proposed",
                    "proposal_source": proposal.source,
                    "index": index,
                },
                stage_run_id=closing.id,
                claim_key=proposal.claim_key,
                snapshot_sha256=snapshot_of(run),
                observed_at=closing.finished_at or closing.updated_at,
                dedupe_key=f"proposal:{closing.id}:{index}",
            ),
        )


def _texts(meta: dict[str, Any]) -> list[str]:
    """One line for each assumption a stage made, in words."""
    found = []
    for item in meta.get("assumptions") or []:
        if isinstance(item, dict) and isinstance(item.get("question"), str):
            found.append(f"{item['question']} Assumed: {item.get('default')}. {item.get('reason')}")
    return found


_QUESTION_CHARS = 200


#: Gate payload keys that describe the question, not the answer: a retry compares without them.
QUESTION_KEYS = ("question", "topic", "gate_action", "shown_lock_id", "shown_entry_ids")
#: The topic of the question that asks, column by column, what the exposure could have changed.
TIMING_TOPIC = "timing"
#: The topic of a smallest effect that matters the researcher stated.
MARGIN_TOPIC = "margin"


def gate_question(gate: dict[str, Any] | None) -> dict[str, Any]:
    """The decision a gate asks, to be kept with the answer: the first line of its prompt without
    the frame label (``question``), its header in lower case (``topic``) and the name the engine
    gave to what it decides (``gate_action``); each is left out when the gate has none. A gate that
    names the lock and the result ids it opens (``data``) keeps them as ``shown_lock_id`` and
    ``shown_entry_ids``: what the researcher was shown when they approved."""
    found: dict[str, Any] = {}
    data = (gate or {}).get("data")
    if isinstance(data, dict) and isinstance(data.get("entry_ids"), list):
        found["shown_entry_ids"] = sorted(str(x) for x in data["entry_ids"])
        found["shown_lock_id"] = str(data.get("lock_id", ""))
    if isinstance((action := (gate or {}).get("action")), str) and action:
        found["gate_action"] = action
    header = (gate or {}).get("header")
    if isinstance(header, str) and header.strip():
        found["topic"] = header.strip().lower()
    prompt = (gate or {}).get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return found
    line = prompt.strip().splitlines()[0].removeprefix("Decision: ").strip()
    if len(line) > _QUESTION_CHARS:
        line = line[: _QUESTION_CHARS - 3].rsplit(" ", 1)[0] + "..."
    return found | {"question": line}


def _words_of(params: Any) -> dict[str, str]:
    """The word the answer gave each named field: only text values count."""
    if not isinstance(params, dict):
        return {}
    return {str(k): v.strip() for k, v in params.items() if isinstance(v, str) and v.strip()}


def record_decision(db, run: ResearchRun, stage: StageRun, decision: StageDecision) -> None:
    """A decision on a stage run, or the researcher's or the PI's answer at one of its gates.

    An answer keeps the words it gave each field (``column=word``) with its text, so an answer
    given column by column is not reduced to the option it chose. An answer of the timing question
    also leaves one record per column, with the column and its word, for a later run on the same
    file to offer back."""
    if decision.id is None:
        decision.id = uuid4()
    payload = decision.payload or {}
    answer = decision.action == "answer_gate"
    given = _words_of(payload.get("params")) if answer else {}
    said = payload.get("text") or payload.get("option_id") if answer else payload.get("note")
    asked = payload.get("question") if answer else None
    words = [
        part
        for part in (
            asked if isinstance(asked, str) else None,
            said if isinstance(said, str) else None,
            ", ".join(f"{k}={v}" for k, v in given.items()) or None,
            decision.reason,
        )
        if isinstance(part, str) and part
    ]
    topic = payload.get("topic") if answer and isinstance(payload.get("topic"), str) else None
    source = _SOURCE_OF_ACTOR.get(decision.actor, "code")
    db.add(
        _record(
            run,
            "answer" if answer else "decision",
            {
                "stage_key": stage.stage_key,
                "status": decision.action,
                "topic": topic,
                "text": " - ".join(words) or None,
            },
            stage_run_id=stage.id,
            snapshot_sha256=snapshot_of(run),
            observed_at=decision.decided_at,
            source=source,
            dedupe_key=f"decision:{decision.id}",
        )
    )
    if topic != TIMING_TOPIC:
        return
    for column, word in given.items():
        db.add(
            _record(
                run,
                "answer",
                {
                    "stage_key": stage.stage_key,
                    "status": decision.action,
                    "topic": topic,
                    "column": column,
                    "word": word.lower(),
                    "text": asked if isinstance(asked, str) else None,
                },
                stage_run_id=stage.id,
                snapshot_sha256=snapshot_of(run),
                observed_at=decision.decided_at,
                source=source,
                dedupe_key=f"decision:{decision.id}:{column}"[:200],
            )
        )


async def record_kept_answer(db, run: ResearchRun, stage: StageRun, kept: KeptAnswer) -> bool:
    """What the newest answer at a gate of the stage run settled, as the stage read it: the
    researcher's word about one column or role, kept from the moment it is given so that a later
    stage run, in this run or the next, can offer it back. Only an answer the researcher gave is
    kept: the answer of the PI or of code is not the researcher's. Returns True when a record was
    added; the same answer sent again adds nothing."""
    decision = await db.scalar(
        select(StageDecision)
        .where(StageDecision.stage_run_id == stage.id, StageDecision.action == "answer_gate")
        .order_by(StageDecision.decided_at.desc(), StageDecision.id.desc())
        .limit(1)
    )
    if decision is None or decision.actor != "user":
        return False
    added = await _add(
        db,
        _record(
            run,
            "answer",
            {
                "stage_key": stage.stage_key,
                "status": decision.action,
                "topic": kept.topic,
                "column": kept.column,
                "word": kept.word,
                "text": kept.question,
            },
            stage_run_id=stage.id,
            snapshot_sha256=snapshot_of(run),
            observed_at=decision.decided_at,
            source="researcher",
            dedupe_key=f"kept:{decision.id}:{kept.topic}:{kept.column}"[:200],
        ),
    )
    if added:
        await db.flush()
    return added


def input_pins(stage: StageRun) -> list[dict[str, str]]:
    """The artifacts a stage run was built on, as pins. The project views are not an object."""
    given = ((stage.config_snapshot or {}).get("inputs") or {}).get("artifacts") or []
    return [
        {"artifact_id": a["artifact_id"], "schema_id": a["schema"], "sha256": a["sha256"].lower()}
        for a in given
        if isinstance(a, dict)
        and a.get("schema") != PROJECT_VIEWS
        and all(isinstance(a.get(k), str) for k in ("artifact_id", "schema", "sha256"))
    ]


async def record_object_pin(db, run: ResearchRun, stage: StageRun, artifact: RunArtifact) -> bool:
    """The artifact a stage run published, pinned by its id and hash with the pins it was built
    on. Returns True when a record was added; the same artifact again adds nothing."""
    added = await _add(
        db,
        _record(
            run,
            "object",
            {
                "stage_key": stage.stage_key,
                "schema_id": artifact.schema_id,
                "artifact_id": str(artifact.id),
                "sha256": artifact.sha256.lower(),
                "pins": input_pins(stage),
            },
            stage_run_id=stage.id,
            snapshot_sha256=snapshot_of(run),
            observed_at=artifact.created_at,
            dedupe_key=f"object:{artifact.id}",
        ),
    )
    if added:
        await db.flush()
    return added


async def record_request(db, run: ResearchRun, stage: StageRun, request: ProjectRequest) -> bool:
    """A request a stage run raised, open, with the scope of the stage as its sender. Only
    recorded: nothing is scheduled from it. The same request again adds nothing."""
    body = request.model_dump(mode="json")
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    added = await _add(
        db,
        _record(
            run,
            "request",
            {
                "stage_key": stage.stage_key,
                "from_scope": stage.stage_key,
                "to": request.to,
                "request_kind": request.kind,
                "reasons": request.reasons,
                "evidence_refs": request.evidence_refs,
                "request_state": "open",
            },
            stage_run_id=stage.id,
            snapshot_sha256=snapshot_of(run),
            source="model",
            dedupe_key=f"request:{stage.id}:{digest}",
        ),
    )
    if added:
        await db.flush()
    return added


async def settle_request(
    db, run: ResearchRun, request: ProjectRecord, state: str, **settled: Any
) -> bool:
    """A request in a new state (answered, declined, superseded): a record that replaces it.
    ``settled`` is what the stage that settled it adds to the record (its scope and reason)."""
    added = await _add(
        db,
        _record(
            run,
            "request",
            {**request.payload, **settled, "request_state": state},
            stage_run_id=request.stage_run_id,
            snapshot_sha256=request.snapshot_sha256,
            source=request.source,
            supersedes=request.id,
            dedupe_key=f"request:{request.id}:{state}",
        ),
    )
    if added:
        await db.flush()
    return added


async def settle_request_of_stage(db, run: ResearchRun, stage: StageRun, settlement: Any) -> bool:
    """The open request ``settlement`` names, replaced by a record in the state the stage gave
    with its reason, as the agent's. Only the scope the request was raised to may settle it, and
    only while no later record has replaced it."""
    try:
        request_id = UUID(settlement.request_id)
    except ValueError:
        return False
    request = await db.get(ProjectRecord, request_id)
    if (
        request is None
        or request.kind != "request"
        or request.project_id != run.project_id
        or (request.payload or {}).get("to") != stage.stage_key
        or (request.payload or {}).get("request_state") != "open"
    ):
        return False
    replaced = await db.scalar(
        select(ProjectRecord.id).where(ProjectRecord.supersedes == request.id)
    )
    if replaced is not None:
        return False
    return await settle_request(
        db,
        run,
        request,
        settlement.state,
        settled_by=stage.stage_key,
        settled_reason=settlement.reason,
    )


async def _kept(db, run: ResearchRun, topic: str, column: str) -> bool:
    """Whether a stage of the run kept a researcher's answer of ``topic`` about ``column``."""
    rows = await db.scalars(
        select(ProjectRecord).where(
            ProjectRecord.run_id == run.id,
            ProjectRecord.kind == "answer",
            ProjectRecord.source == "researcher",
            ProjectRecord.dedupe_key.like("kept:%"),
        )
    )
    return any(
        (r.payload or {}).get("topic") == topic and (r.payload or {}).get("column") == column
        for r in rows.all()
    )


def _pair(hypothesis: dict[str, Any]) -> str | None:
    """The ``exposure|outcome`` columns of a plan hypothesis's program; None without both."""
    program = hypothesis.get("program") or {}
    exposure, outcome = program.get("exposure") or [], program.get("outcome") or []
    if not exposure or not outcome:
        return None
    return f"{'+'.join(map(str, exposure))}|{'+'.join(map(str, outcome))}"


def _margin_line(hid: str, rule: dict[str, Any]) -> str:
    unit = rule.get("sesoi_unit")
    return (
        f"{hid}: the smallest effect that matters is {rule['sesoi']:g}"
        + (f" ({unit})" if isinstance(unit, str) and unit else "")
        + ", as the researcher stated it"
    )


async def record_plan(db, app_state, run: ResearchRun, stage: StageRun) -> None:
    """What an accepted experiment design plan learned, for the runs after it: one ``rival``
    record per rival explanation a hypothesis names, open or handled, and one ``answer`` record
    per smallest effect that matters the researcher stated. Only words the plan holds and the
    margin the researcher typed are copied: a plan is written before the lock, so nothing in it was
    computed on the confirmation rows, and its first answers and estimates are never copied."""
    if stage.status != "ACCEPTED" or stage.engine_key != PLAN_ENGINE_KEY:
        return
    try:
        plan = AnalysisPlan.model_validate_json(
            await _body(app_state, await _latest(db, stage, PLAN_SCHEMA)) or b""
        )
    except (OSError, ValueError, ValidationError):
        return
    snapshot = snapshot_of(run)
    observed = stage.finished_at or stage.updated_at
    for hypothesis in plan.hypotheses:
        hid = str(hypothesis.get("id") or "")
        claim = (
            hypothesis.get("claim_key") if isinstance(hypothesis.get("claim_key"), str) else None
        )
        pair = _pair(hypothesis)
        for index, rival in enumerate(hypothesis.get("rivals") or []):
            statement = rival.get("statement") if isinstance(rival, dict) else None
            if not isinstance(statement, str) or not statement.strip():
                continue
            await _add(
                db,
                _record(
                    run,
                    "rival",
                    {
                        "stage_key": stage.stage_key,
                        "topic": str(rival.get("kind") or "rival"),
                        "column": pair,
                        "columns": _words(rival.get("columns")),
                        "status": "handled" if rival.get("handled") is True else "open",
                        "text": statement.strip(),
                    },
                    stage_run_id=stage.id,
                    claim_key=claim,
                    hypothesis_ids=[hid] if hid else [],
                    snapshot_sha256=snapshot,
                    observed_at=observed,
                    source="model",
                    dedupe_key=f"rival:{stage.id}:{hid}:{index}"[:200],
                ),
            )
        rule = hypothesis.get("decision_rule") or {}
        sesoi = rule.get("sesoi")
        stated = rule.get("sesoi_source_kind") == "researcher"
        if stated and (
            rule.get("sesoi_carried")
            or (pair is not None and await _kept(db, run, MARGIN_TOPIC, pair))
        ):
            # the stage kept the answer as it was given, with its question and the units typed,
            # or used an answer the project already holds; the plan's value may be converted (a
            # log odds ratio for a share), so it would only hide that answer under a new one
            continue
        if stated and isinstance(sesoi, int | float) and not isinstance(sesoi, bool):
            await _add(
                db,
                _record(
                    run,
                    "answer",
                    {
                        "stage_key": stage.stage_key,
                        "topic": MARGIN_TOPIC,
                        "column": pair,
                        "word": f"{sesoi:g}",
                        "text": _margin_line(hid, rule),
                    },
                    stage_run_id=stage.id,
                    claim_key=claim,
                    hypothesis_ids=[hid] if hid else [],
                    snapshot_sha256=snapshot,
                    observed_at=observed,
                    source="researcher",
                    dedupe_key=f"margin:{stage.id}:{hid}"[:200],
                ),
            )


def note_refusal(
    text: str, known_ids: Iterable[str], known_claims: Iterable[str] = ()
) -> str | None:
    """Why a note is refused, or None: the validator the PI uses (``logos_contract.note_refusal``)
    over the record ids and claim keys of the project."""
    return contract_note_refusal(text, known_ids, known_claims)


#: The objects whose decision records a premise is read from: the hand-off objects, and the
#: records the design stage publishes as the researcher answers, so a stage run that stops before
#: it ends keeps them. It comes last: a plan that was published says more of its orders.
_RECORD_SCHEMAS = (
    *(
        HANDOFF_SCHEMAS[model]
        for model in (DatasetSnapshot, HypothesisSet, AnalysisPlan, EvidenceBundle)
    ),
    EXPERIMENT_DESIGN_DECISIONS,
)


async def file_of_run(db, run: ResearchRun) -> str | None:
    """The sha256 of the dataset file the run reads: its snapshot, else the file it started on."""
    snapshot = snapshot_of(run)
    if snapshot is not None or run.dataset_version_id is None:
        return snapshot
    return await db.scalar(
        select(DatasetVersion.sha256).where(DatasetVersion.id == run.dataset_version_id)
    )


def settles(decision: Decision, raw: dict[str, Any] | None = None) -> bool:
    """Whether ``decision`` is a fact of the file the researcher stated in this run: confirmed by
    them, of a kind in ``SETTLED_KINDS``, and not a record an earlier run carried in. With the
    published object ``raw`` that holds it, also a covariate that stood in a question map whose
    exposure or outcome the researcher confirmed: the agent's choice, kept as the agent's."""
    if carried_from(decision) is not None:
        return False
    if is_standing_covariate(decision):
        return any(
            isinstance(r, dict)
            and r.get("kind") == QUESTION_COLUMN
            and r.get("by") == "researcher"
            and r.get("status") == "confirmed"
            and str(r.get("subject", "")).startswith(("exposure:", "outcome:"))
            for r in (raw or {}).get("decisions") or []
        )
    if is_code_added_set(decision):
        # code's columns travel only with the set the researcher approved in the same object
        base = decision.subject.removesuffix(CODE_ADDED_SUFFIX)
        return any(
            isinstance(r, dict)
            and r.get("kind") == ADJUSTMENT_SET
            and r.get("subject") == base
            and r.get("by") == "researcher"
            and r.get("status") == "confirmed"
            for r in (raw or {}).get("decisions") or []
        )
    return (
        decision.by == "researcher"
        and decision.status == "confirmed"
        and decision.kind in SETTLED_KINDS
    )


async def record_premise(
    db,
    run: ResearchRun,
    decision: Decision,
    *,
    stage_run_id: UUID | None,
    question: str | None,
    observed_at: datetime | None,
    exposure: Sequence[str] = (),
    raw: dict[str, Any] | None = None,
) -> bool:
    """One premise the researcher settled on the run's dataset file: the decision record itself,
    the question it answered when known, the run and the owner of the run. An order
    (``column_time``) is about one exposure: it is written with the ``exposure`` it was settled
    against, and not at all when that is not known. A newer answer on the same kind, subject and
    exposure of the same file supersedes the newest one before it, which stays. Returns True when
    a record was added; writing the same decision again adds nothing."""
    against = sorted(set(exposure)) if decision.kind == COLUMN_TIME else []
    if not settles(decision, raw) or (decision.kind == COLUMN_TIME and not against):
        return False
    file = await file_of_run(db, run)
    if file is None:
        return False
    on = "+".join(against)
    # the records of a stage run are numbered from one, so a stage run that starts again in the
    # run names its own answer as an earlier one did: the content tells them apart
    said = hashlib.sha256(decision.model_dump_json().encode()).hexdigest()[:12]
    key = f"premise:{run.id}:{decision.id}:{said}:{on}"[:200]
    if await _exists(db, key):
        return False
    subject = f"{decision.kind}:{decision.subject}" + (f"|{on}" if on else "")
    subject = subject[:400]
    earlier = await db.scalar(
        select(ProjectRecord.id)
        .where(
            ProjectRecord.project_id == run.project_id,
            ProjectRecord.kind == "premise",
            ProjectRecord.claim_key == subject,
            ProjectRecord.snapshot_sha256 == file,
        )
        .order_by(ProjectRecord.observed_at.desc(), ProjectRecord.recorded_at.desc())
        .limit(1)
    )
    db.add(
        _record(
            run,
            "premise",
            {
                "stage_key": decision.stage,
                "decision": decision.model_dump(mode="json"),
                "question": question,
                "owner": str(run.created_by_user_id),
                "exposure": against or None,
            },
            stage_run_id=stage_run_id,
            claim_key=subject,
            snapshot_sha256=file,
            observed_at=observed_at,
            supersedes=earlier,
            source="researcher",
            dedupe_key=key,
        )
    )
    await db.flush()
    return True


async def _question_of(db, run: ResearchRun, column: str) -> str | None:
    """The question of the researcher's newest answer in the run that named ``column`` in its
    words (an answer given column by column), as its gate put it."""
    rows = await db.scalars(
        select(StageDecision)
        .join(StageRun, StageRun.id == StageDecision.stage_run_id)
        .where(
            StageRun.research_run_id == run.id,
            StageDecision.action == "answer_gate",
            StageDecision.actor == "user",
        )
        .order_by(StageDecision.decided_at.desc(), StageDecision.id.desc())
    )
    for decision in rows.all():
        payload = decision.payload or {}
        if column in _words_of(payload.get("params")) and isinstance(payload.get("question"), str):
            return payload["question"]
    return None


async def record_premises(db, app_state, run: ResearchRun, stage: StageRun) -> None:
    """The premises the researcher settled that the hand-off object a stage run published holds
    (``settles``): one project record each, for the later runs on the same file. Only the
    researcher's records are read; an agent's or code's never become one."""
    # a stage run that failed or was stopped published no plan, but what it published as the
    # researcher answered still counts
    if stage.status not in ("COMPLETED", "ACCEPTED", "SUPERSEDED", "FAILED", "STOPPED"):
        return
    for schema in _RECORD_SCHEMAS:
        try:
            raw = json.loads(await _body(app_state, await _latest(db, stage, schema)) or b"{}")
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        for item in raw.get("decisions") or []:
            try:
                decision = Decision.model_validate(item)
            except ValidationError:
                continue
            if not settles(decision, raw):
                continue
            # an order is written once for each exposure it was settled against; a fact of the
            # file once
            for exposure in exposures_of(raw, decision) if decision.kind == COLUMN_TIME else [[]]:
                await record_premise(
                    db,
                    run,
                    decision,
                    stage_run_id=stage.id,
                    question=await _question_of(db, run, decision.subject),
                    observed_at=stage.finished_at,
                    exposure=exposure,
                    raw=raw,
                )


def _sent_back_words(decision: StageDecision | None) -> str | None:
    """The note and the findings of a send-back, in the words they were sent with."""
    if decision is None or decision.action != "send_back":
        return None
    payload = decision.payload or {}
    found = [
        f"{f.get('severity') or 'finding'}: {f['issue']}"
        for f in payload.get("findings") or []
        if isinstance(f, dict) and f.get("issue")
    ]
    words = [str(payload["note"]).strip()] if payload.get("note") else []
    return "\n".join([*words, *found]) or None


#: The stages whose redo reads its own earlier ledger entries, each with the schema of the object
#: it publishes that carries the ``ledger``: the design stage's plan, the hypothesis stage's set.
LEDGER_OBJECTS = {
    PLAN_ENGINE_KEY: PLAN_SCHEMA,
    HYPOTHESIS_HYPOTHESES.split(".")[0]: HANDOFF_SCHEMAS[HypothesisSet],
}


async def earlier_tries(db, app_state, run: ResearchRun, stage_key: str) -> list[EarlierTry]:
    """The earlier tries of ``stage_key`` in this run that published the object of their stage
    that carries the research ledger (``LEDGER_OBJECTS``) and were replaced (superseded, failed or
    stopped): each with the ledger of that object, read from the stored artifact, and the
    send-back that started the next try."""
    rows = (
        await db.scalars(
            select(StageRun).where(
                StageRun.research_run_id == run.id,
                StageRun.stage_key == stage_key,
                StageRun.engine_key.in_(tuple(LEDGER_OBJECTS)),
                StageRun.status.in_(("SUPERSEDED", "FAILED", "STOPPED")),
            )
        )
    ).all()
    found = []
    for row in rows:
        try:
            raw = json.loads(
                await _body(app_state, await _latest(db, row, LEDGER_OBJECTS[row.engine_key]))
                or b"{}"
            )
        except (OSError, ValueError):
            continue
        ledger = raw.get("ledger") if isinstance(raw, dict) else None
        if not isinstance(ledger, list) or not ledger:
            continue
        origin = await db.scalar(
            select(StageRun.origin_decision_id).where(StageRun.prior_stage_run_id == row.id)
        )
        sent = await db.get(StageDecision, origin) if origin is not None else None
        found.append(EarlierTry(row.iteration, ledger, _sent_back_words(sent), row.engine_key))
    return found


def exposures_of(raw: dict[str, Any], decision: Decision) -> list[list[str]]:
    """The exposures a researcher's order of a column in a published object was settled
    against: in a plan, the exposure of each hypothesis whose timing answers hold the column; in
    a dataset snapshot, the exposure columns of its question map; in the records a design stage
    published as it went, the exposures it read the order against (``orders``, by column); in a
    hypothesis set, the exposure of each of its hypotheses. Empty
    when the object does not say, and then the order is not carried."""
    column = decision.subject
    found: list[list[str]] = []
    orders = raw.get("orders") if isinstance(raw.get("orders"), dict) else {}
    for exposure in orders.get(column) or []:
        if isinstance(exposure, list) and exposure and all(isinstance(e, str) for e in exposure):
            found.append(exposure)
    robustness = raw.get("robustness") if isinstance(raw.get("robustness"), dict) else {}
    for hypothesis in raw.get("hypotheses") or []:
        if not isinstance(hypothesis, dict):
            continue
        entry = robustness.get(str(hypothesis.get("id"))) or {}
        program = hypothesis.get("program") or {}
        exposure = [e for e in program.get("exposure") or [] if isinstance(e, str)]
        if exposure and column in (entry.get("timing_answers") or {}):
            found.append(exposure)
        # a hypothesis set holds no timing answers: the order the researcher typed there was read
        # against the exposure of each hypothesis of the set
        top = [e for e in hypothesis.get("exposure") or [] if isinstance(e, str)]
        if decision.stage == "hypothesis" and top:
            found.append(top)
    if decision.stage == "dataset":
        exposure = [
            str(row["column"])
            for row in raw.get("question_map") or []
            if isinstance(row, dict) and row.get("kind") == "exposure" and row.get("column")
        ]
        if exposure:
            found.append(exposure)
    unique = {tuple(sorted(set(e))) for e in found}
    return [list(e) for e in sorted(unique)]


async def run_premises(
    db, run: ResearchRun, *, through_iteration: int | None = None
) -> list[SettledPremise]:
    """The premises in force on the run's dataset file for the run's owner, from every run of the
    project, this one included: what the package of the run reads its findings under. With
    ``through_iteration``, a premise this run settled on a later iteration's stage is left out."""
    rows = (
        await db.scalars(
            select(ProjectRecord).where(
                ProjectRecord.project_id == run.project_id, ProjectRecord.kind == "premise"
            )
        )
    ).all()
    if through_iteration is not None:
        later = {
            row
            for row in await db.scalars(
                select(StageRun.id).where(
                    StageRun.research_run_id == run.id, StageRun.iteration > through_iteration
                )
            )
        }
        rows = [r for r in rows if not (r.run_id == run.id and r.stage_run_id in later)]
    return settled_premises(rows, await file_of_run(db, run), str(run.created_by_user_id))


async def _known_references(db, project_id: UUID) -> tuple[set[str], set[str]]:
    """The record ids and the claim keys of a project: what a note's tokens may name."""
    records = {
        str(i)
        for i in await db.scalars(
            select(ProjectRecord.id).where(ProjectRecord.project_id == project_id)
        )
    }
    claims = set(
        await db.scalars(
            select(ProjectRecord.claim_key).where(
                ProjectRecord.project_id == project_id, ProjectRecord.claim_key.is_not(None)
            )
        )
    )
    return records, claims


async def add_note(
    db, run: ResearchRun, text: str, *, stage_run_id: UUID | None = None
) -> ProjectRecord:
    """Store a model's note after it passes the validator. Raises `NoteRefused`."""
    records, claims = await _known_references(db, run.project_id)
    reason = note_refusal(text, records, claims)
    if reason is not None:
        raise NoteRefused(reason)
    record = _record(
        run,
        "note",
        {"text": text.strip()},
        stage_run_id=stage_run_id,
        snapshot_sha256=snapshot_of(run),
        source="model",
    )
    db.add(record)
    return record


async def record_pi_note(db, run: ResearchRun, note: PiNote, *, validate: bool) -> bool:
    """Copy a lab notebook entry into the project record as a `note` record: the PI's entry has
    source `model`, the researcher's `researcher`, and its kind goes into the payload. With
    `validate` a PI entry that fails the note validator is not copied. Returns True when a record
    was added; copying the same entry again adds nothing."""
    if note.id is None:
        await db.flush()
    if validate and note.actor == "pi":
        records, claims = await _known_references(db, run.project_id)
        reason = note_refusal(note.text, records, claims)
        if reason is not None:
            logger.info(
                "lab notebook entry %s is not copied to the project record: %s", note.id, reason
            )
            return False
    added = await _add(
        db,
        _record(
            run,
            "note",
            {"text": note.text, "note_kind": note.kind, "stage_key": note.stage_key},
            observed_at=note.created_at,
            snapshot_sha256=snapshot_of(run),
            source=_SOURCE_OF_ACTOR.get(note.actor, "code"),
            dedupe_key=f"pinote:{note.id}",
        ),
    )
    if added:
        await db.flush()  # the next copy of the same entry finds this record
    return added


async def _backfill_notes(db, runs: dict[UUID, ResearchRun]) -> None:
    notes = await db.scalars(
        select(PiNote)
        .where(PiNote.research_run_id.in_(runs))
        .order_by(PiNote.created_at, PiNote.id)
    )
    for note in notes.all():
        await record_pi_note(db, runs[note.research_run_id], note, validate=False)


async def backfill_project(db, app_state, project_id: UUID) -> None:
    """Write the records that the stored runs and decisions of a project lack. A record that fails
    to build is logged and skipped; the next call tries again."""
    runs = {
        r.id: r
        for r in await db.scalars(select(ResearchRun).where(ResearchRun.project_id == project_id))
    }
    if not runs:
        return
    stages = await db.scalars(
        select(StageRun)
        .where(StageRun.research_run_id.in_(runs), StageRun.status.in_(ENDED))
        .order_by(StageRun.created_at, StageRun.id)
    )
    by_id = {}
    for stage in stages.all():
        by_id[stage.id] = stage
        run = runs[stage.research_run_id]
        try:
            async with db.begin_nested():
                await record_stage_end(db, run, stage)
                await record_stage_tests(db, app_state, run, stage)
                await record_plan(db, app_state, run, stage)
                await record_premises(db, app_state, run, stage)
        except Exception:
            logger.exception("project record of stage run %s failed", stage.id)
    for run in runs.values():
        try:
            async with db.begin_nested():
                await record_run_close(db, app_state, run)
        except Exception:
            logger.exception("next research of run %s failed", run.id)
    await _backfill_notes(db, runs)
    if not by_id:
        return
    decisions = await db.scalars(
        select(StageDecision)
        .where(StageDecision.stage_run_id.in_(by_id), StageDecision.status == "applied")
        .order_by(StageDecision.decided_at, StageDecision.id)
    )
    for decision in decisions.all():
        stage = by_id[decision.stage_run_id]
        if not await _exists(db, f"decision:{decision.id}"):
            record_decision(db, runs[stage.research_run_id], stage, decision)
