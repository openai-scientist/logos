"""The project record: written by code at each stage-run end, decision and answer; read back as
views that go to the next stage run as a frozen file."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from logos_contract import (
    HYPOTHESIS_HYPOTHESES,
    EvidenceRecord,
    EvidenceRecords,
    Inputs,
    Intent,
)
from logos_contract.artifacts import PROJECT_VIEWS, ProjectViews
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    ConfirmationTier,
    EvidenceBundle,
    LaneCandidate,
)
from sqlalchemy import select

import management.research.project_artifact as project_artifact
from management.datasets.models import Dataset, DatasetVersion
from management.identity.models import User
from management.infra.file_store import put_json
from management.projects.models import Project
from management.research.case import new_case
from management.research.jobs.models import ResearchSeal
from management.research.models import (
    ProjectRecord,
    RunArtifact,
    StageDecision,
    StageRun,
)
from management.research.orchestrator import start_research_run, start_stage
from management.research.project_artifact import build_project_views
from management.research.project_record import (
    NoteRefused,
    add_note,
    backfill_project,
    record_decision,
)
from management.research.stage_runs import sync_run_status
from tests.helpers.research import open_pipeline

DESIGN = "experiment_design"
CLAIM = "remote_work|job_satisfaction|>0"
FIRST_SNAPSHOT, SECOND_SNAPSHOT = "1" * 64, "2" * 64
SPLIT = "5" * 64
LOCK_SPLIT = "8" * 64  # the digest of the lock; the seal holds another digest of the same split
MARKER = 0.123456789


def dataset_block(snapshot: str) -> dict:
    return {
        "dataset_version_id": str(uuid4()),
        "snapshot_sha256": snapshot,
        "card_sha256": "9" * 64,
        "storage": "platform",
    }


async def publish_json(harness, db, run, stage, schema, body: dict) -> None:
    key = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, key, body)
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=stage.id,
            schema_id=schema,
            version=1,
            kind="other",
            filename="body.json",
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )
    await db.flush()


def judged(record_id: str, verdict: str = "supported") -> EvidenceRecord:
    return EvidenceRecord(
        record_id=record_id,
        analysis_id="E1",
        hypothesis_ids=["H1"],
        role="primary",
        claim_key=CLAIM,
        claim_scope="scope1",
        estimate=MARKER,
        ci_low=MARKER,
        ci_high=MARKER,
        p=MARKER,
        e_value=MARKER,
        evidence_rows=f"confirmatory:{'7' * 64}:{SPLIT}",
        verdict=verdict,
        reason="the rule holds",
        confirmatory=True,
        grade="B",
        seal_id="seal",
        spec_sha256="8" * 64,
        snapshot_sha256="6" * 64,
    )


async def execution_stage(
    harness, db, run, *, status="COMPLETED", scans=0, screen_tests=0, failure=None, lock=None
):
    stage = StageRun(
        research_run_id=run.id,
        stage_key="execution",
        engine_key="execution",
        status=status,
        failure=failure,
        finished_at=datetime.now(UTC),
    )
    db.add(stage)
    await db.flush()
    if failure is None:
        records = EvidenceRecords(engine_run_id=str(stage.id), records=[judged(f"{run.id}/E1")])
        await publish_json(
            harness,
            db,
            run,
            stage,
            records.schema_id,
            records.model_dump(mode="json", by_alias=True),
        )
        ledger = [
            {
                "procedure": "subgroup_scan",
                "arguments": {"hypothesis_id": "H1", "modifiers": ["site", "age_group"]},
                "signal": MARKER,
                "noise_bar": MARKER,
            }
        ] * scans
        bundle = EvidenceBundle(
            id="bundle",
            version=1,
            tried_ledger=ledger,
            diagnostics=[{"kind": "exposure_screen", "tests": screen_tests}],
            replication_package={"lock": {"split_digest": lock}} if lock else {},
        )
        await publish_json(
            harness,
            db,
            run,
            stage,
            HANDOFF_SCHEMAS[EvidenceBundle],
            bundle.model_dump(mode="json", by_alias=True),
        )
    return stage


async def version_of(db, run, sha: str) -> DatasetVersion:
    dataset = Dataset(
        project_id=run.project_id, name=f"d-{uuid4()}", created_by_user_id=run.created_by_user_id
    )
    db.add(dataset)
    await db.flush()
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_number=1,
        storage_key=f"k-{uuid4()}",
        original_filename="d.csv",
        size_bytes=1,
        sha256=sha,
        row_count=1,
        column_names=["a"],
        source_type="upload",
        created_by_user_id=run.created_by_user_id,
    )
    db.add(version)
    await db.flush()
    return version


async def seal(db, run, snapshot: str) -> None:
    db.add(
        ResearchSeal(
            research_run_id=run.id,
            stage_key=DESIGN,
            plan_sha256="a" * 64,
            spec_sha256="b" * 64,
            case_version=1,
            dataset_version_id=(await version_of(db, run, snapshot)).id,
            snapshot_sha256=snapshot,
            card_sha256="c" * 64,
            split_mask_sha256=SPLIT,
            confirmatory=True,
        )
    )
    await db.flush()


async def records_of(db, run=None):
    query = select(ProjectRecord).order_by(ProjectRecord.recorded_at, ProjectRecord.id)
    if run is not None:
        query = query.where(ProjectRecord.run_id == run.id)
    return (await db.scalars(query)).all()


@pytest.fixture
async def world(tmp_path):
    """A finished first run and a new run of the same project that has not started a stage."""
    async with open_pipeline(tmp_path) as (harness, db, first, _stage, fakes):
        first.status = "completed"
        first.research_case = first.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
        await db.flush()
        project = await db.get(Project, first.project_id)
        user = await db.get(User, first.created_by_user_id)
        second = await start_research_run(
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
        second.research_case = second.research_case | {"dataset": dataset_block(SECOND_SNAPSHOT)}
        await db.flush()
        yield harness, db, first, second, fakes


async def start_design(harness, db, run):
    config = harness.app.state.settings.pipelines["default"][1]
    return await start_stage(db, harness.app.state, run, config, inputs=Inputs())


async def views_sent(harness, db, row, fakes) -> ProjectViews | None:
    sent = fakes[DESIGN].requests[-1]
    assert sent.stage_run_id == str(row.id)
    refs = [a for a in sent.inputs.artifacts if a.schema_id == PROJECT_VIEWS]
    if not refs:
        return None
    (ref,) = refs
    artifact = await db.get(RunArtifact, UUID(ref.artifact_id))
    assert artifact.sha256 == ref.sha256 and artifact.stage_run_id == row.id
    body = b"".join([c async for c in harness.app.state.file_store.open(artifact.storage_key)])
    return ProjectViews.model_validate_json(body)


async def test_every_stage_end_leaves_one_record_whatever_its_status_and_a_backfill_adds_nothing(
    world,
):
    harness, db, first, _second, _ = world
    stages = [
        await execution_stage(harness, db, first, status=status, failure=failure)
        for status, failure in (
            ("COMPLETED", None),
            ("FAILED", {"message": "the runner went offline"}),
            ("STOPPED", {"message": "stopped by the researcher"}),
            ("SUPERSEDED", None),
        )
    ]
    for stage in stages:
        await sync_run_status(db, first, stage=stage)
    await db.flush()

    outcomes = [r for r in await records_of(db, first) if r.kind == "stage_outcome"]
    assert sorted(r.payload["status"] for r in outcomes) == [
        "COMPLETED",
        "FAILED",
        "STOPPED",
        "SUPERSEDED",
    ]
    failed = next(r for r in outcomes if r.payload["status"] == "FAILED")
    assert failed.payload["text"] == "the runner went offline" and failed.source == "code"

    before = len(await records_of(db))
    await backfill_project(db, harness.app.state, first.project_id)
    await backfill_project(db, harness.app.state, first.project_id)
    await db.flush()
    after = await records_of(db)
    assert len(after) > before  # the backfill wrote the tests the stage end did not
    again = len(after)
    await backfill_project(db, harness.app.state, first.project_id)
    await db.flush()
    assert len(await records_of(db)) == again


async def test_a_record_is_never_changed_or_deleted(world):
    harness, db, first, _second, _ = world
    stage = await execution_stage(harness, db, first)
    await sync_run_status(db, first, stage=stage)
    await db.flush()
    record = (await records_of(db, first))[0]

    record.payload = {"text": "rewritten"}
    with pytest.raises(ValueError, match="never changed"):
        await db.flush()
    await db.rollback()


async def test_decisions_and_researcher_answers_are_recorded_with_who_made_them(world):
    harness, db, first, _second, _ = world
    stage = await execution_stage(harness, db, first)
    answer = StageDecision(
        stage_run_id=stage.id,
        gate_id="g1",
        action="answer_gate",
        payload={"text": "keep the older cohort", "question": "Which cohort stays?"},
        actor="user",
    )
    accept = StageDecision(stage_run_id=stage.id, action="accept", actor="pi", reason="all good")
    db.add_all([answer, accept])
    await db.flush()

    record_decision(db, first, stage, answer)
    record_decision(db, first, stage, accept)
    await db.flush()

    found = {r.kind: r for r in await records_of(db, first)}
    assert found["answer"].source == "researcher"
    assert found["answer"].payload["text"] == "Which cohort stays? - keep the older cohort"
    assert found["decision"].source == "model" and found["decision"].payload["status"] == "accept"


async def test_a_second_run_reads_the_first_runs_dead_end_and_tests_in_a_frozen_file(world):
    harness, db, first, second, fakes = world
    await seal(db, first, FIRST_SNAPSHOT)
    await execution_stage(harness, db, first, scans=2)
    await execution_stage(
        harness, db, first, status="FAILED", failure={"message": "the runner went offline"}
    )

    row = await start_design(harness, db, second)

    views = await views_sent(harness, db, row, fakes)
    assert views is not None and views.run_id == str(second.id)
    assert "failed in run " + str(first.id)[:8] in views.brief
    assert "the runner went offline" in views.brief
    assert f"{CLAIM} @scope1" in views.brief
    # the viewing run is on another snapshot: the verdict word and the grade are shown
    claim = next(c for c in views.claims if c.claim_key == CLAIM)
    assert (claim.status, claim.verdicts[0].verdict, claim.verdicts[0].grade) == (
        "supported",
        "supported",
        "B",
    )
    scans = [t for t in views.tried if t.procedure == "subgroup_scan"]
    assert [(t.snapshot_sha256, t.rows, t.count) for t in scans] == [(FIRST_SNAPSHOT, SPLIT, 2)]
    # the request and the stored snapshot both carry the same file
    assert any(a["schema"] == PROJECT_VIEWS for a in row.config_snapshot["inputs"]["artifacts"])


async def test_a_later_run_reads_how_many_tests_a_screen_ran(world):
    harness, db, first, second, fakes = world
    await seal(db, first, FIRST_SNAPSHOT)
    await execution_stage(harness, db, first, screen_tests=46)
    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)
    screens = [t for t in views.tried if t.procedure == "exposure_scan"]
    assert [(t.snapshot_sha256, t.rows, t.count) for t in screens] == [(FIRST_SNAPSHOT, SPLIT, 46)]


async def test_no_estimate_reaches_the_file_the_stage_reads(world):
    harness, db, first, second, fakes = world
    await seal(db, first, FIRST_SNAPSHOT)
    stage = await execution_stage(harness, db, first, scans=1)
    source = await db.scalar(
        select(RunArtifact).where(
            RunArtifact.stage_run_id == stage.id, RunArtifact.schema_id == "evidence.records/v1"
        )
    )
    held = b"".join([c async for c in harness.app.state.file_store.open(source.storage_key)])
    assert str(MARKER) in held.decode()  # positive control: the source of the records holds it

    row = await start_design(harness, db, second)

    views = await views_sent(harness, db, row, fakes)
    assert views is not None and views.records
    assert str(MARKER) not in views.model_dump_json(by_alias=True)
    assert str(MARKER) not in json.dumps([r.payload for r in await records_of(db)], default=str)


async def test_a_run_on_the_same_snapshot_gets_no_verdict_word(world):
    harness, db, first, second, fakes = world
    second.research_case = second.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    await seal(db, first, FIRST_SNAPSHOT)
    await execution_stage(harness, db, first)

    row = await start_design(harness, db, second)

    views = await views_sent(harness, db, row, fakes)
    assert views is not None
    claim = next(c for c in views.claims if c.claim_key == CLAIM)
    assert claim.tests == 1 and claim.verdicts == [] and claim.status == "unresolved"
    assert all(r.verdict is None and r.grade is None for r in views.records)


async def test_a_first_run_with_no_record_gets_no_file(world):
    harness, db, first, _second, fakes = world

    row = await start_design(harness, db, first)

    assert await views_sent(harness, db, row, fakes) is None


async def test_a_failure_to_build_the_views_gives_an_empty_file_with_a_gap_and_the_run_goes_on(
    world, monkeypatch
):
    harness, db, first, second, fakes = world
    await execution_stage(harness, db, first)

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(project_artifact, "build_views", broken)

    row = await start_design(harness, db, second)

    views = await views_sent(harness, db, row, fakes)
    assert views is not None and views.records == [] and views.brief == ""
    assert "could not be built (RuntimeError)" in views.gaps[0]
    assert row.status == "RUNNING" and second.status in ("running", "awaiting_review")


async def test_a_replay_of_the_stored_records_gives_the_same_views(world):
    harness, db, first, second, _ = world
    await seal(db, first, FIRST_SNAPSHOT)
    await execution_stage(harness, db, first, scans=3)

    one = await build_project_views(db, harness.app.state, second)
    two = await build_project_views(db, harness.app.state, second)

    assert one is not None
    assert one.model_dump_json(by_alias=True) == two.model_dump_json(by_alias=True)


async def test_a_note_is_stored_only_after_it_passes_the_validator(world):
    harness, db, first, _second, _ = world
    stage = await execution_stage(harness, db, first)
    await sync_run_status(db, first, stage=stage)
    await db.flush()
    anchor = (await records_of(db, first))[0]

    for bad in ("the effect is 0.4", "see {{record:" + str(uuid4()) + "}}"):
        with pytest.raises(NoteRefused):
            await add_note(db, first, bad)
    note = await add_note(db, first, f"the dead end is in {{{{record:{anchor.id}}}}}")
    await db.flush()

    stored = [r for r in await records_of(db, first) if r.kind == "note"]
    assert [r.id for r in stored] == [note.id] and note.source == "model"


async def test_a_backfill_copies_the_lab_notebook_into_note_records_once(world):
    _harness, db, first, _second, _ = world
    from management.research.pi.service import add_note as add_pi_note

    mine = add_pi_note(db, first, "lesson", "the dead end is an old one", "pi", stage_key=DESIGN)
    theirs = add_pi_note(db, first, "directive", "use public data only", "user")
    await db.flush()

    await backfill_project(db, _harness.app.state, first.project_id)
    await backfill_project(db, _harness.app.state, first.project_id)

    copied = {
        r.dedupe_key: r
        for r in await records_of(db, first)
        if r.kind == "note" and r.dedupe_key and r.dedupe_key.startswith("pinote:")
    }
    assert set(copied) == {f"pinote:{mine.id}", f"pinote:{theirs.id}"}
    assert copied[f"pinote:{mine.id}"].source == "model"
    assert copied[f"pinote:{mine.id}"].payload["note_kind"] == "lesson"
    assert copied[f"pinote:{theirs.id}"].source == "researcher"
    assert copied[f"pinote:{theirs.id}"].payload["text"] == "use public data only"
    assert (await db.get(type(mine), mine.id)).text == "the dead end is an old one"


async def test_a_pi_note_that_fails_the_validator_stays_in_the_notebook_but_not_the_record(world):
    from management.research.pi.service import add_note as add_pi_note
    from management.research.project_record import record_pi_note

    _harness, db, first, _second, _ = world
    bad = add_pi_note(db, first, "lesson", "the effect was 0.4", "pi")
    good = add_pi_note(db, first, "lesson", "the effect looked small", "pi")
    await db.flush()

    assert await record_pi_note(db, first, bad, validate=True) is False
    assert await record_pi_note(db, first, good, validate=True) is True
    assert await record_pi_note(db, first, good, validate=True) is False  # written already
    await db.flush()

    keys = {r.dedupe_key for r in await records_of(db, first)}
    assert f"pinote:{good.id}" in keys and f"pinote:{bad.id}" not in keys


def tried_on(views, procedure: str, rows: str) -> int:
    """What the execution stage counts as earlier tests: the same snapshot and the same rows key."""
    return sum(
        t.count
        for t in views.tried
        if t.procedure == procedure
        and t.snapshot_sha256 == views.snapshot_sha256
        and t.rows == rows
    )


async def test_a_second_run_on_the_same_file_finds_the_scans_and_screens_by_the_lock_digest(world):
    harness, db, first, second, fakes = world
    second.research_case = second.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    await seal(db, first, FIRST_SNAPSHOT)
    await execution_stage(harness, db, first, scans=1, screen_tests=46, lock=LOCK_SPLIT)

    row = await start_design(harness, db, second)

    views = await views_sent(harness, db, row, fakes)
    assert tried_on(views, "subgroup_scan", LOCK_SPLIT) == 1
    assert tried_on(views, "exposure_scan", LOCK_SPLIT) == 46
    # positive control: the seal's digest finds nothing, which was the defect
    assert tried_on(views, "subgroup_scan", SPLIT) == 0


async def test_a_bundle_without_a_lock_digest_keeps_the_seal_digest(world):
    harness, db, first, second, fakes = world
    second.research_case = second.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    await seal(db, first, FIRST_SNAPSHOT)
    await execution_stage(harness, db, first, scans=1)

    views = await views_sent(harness, db, await start_design(harness, db, second), fakes)
    assert tried_on(views, "subgroup_scan", SPLIT) == 1


async def closed_execution(harness, db, run, *, verdicts=(), candidates=()):
    """An accepted execution stage whose bundle holds the given main verdicts and candidates."""
    stage = StageRun(
        research_run_id=run.id,
        stage_key="execution",
        engine_key="execution",
        status="ACCEPTED",
        finished_at=datetime.now(UTC),
    )
    db.add(stage)
    await db.flush()
    bundle = EvidenceBundle(
        id="bundle",
        version=1,
        confirmatory_results=[{"experiment_id": v["experiment_id"]} for v in verdicts],
        verdicts=list(verdicts),
        candidates=list(candidates),
    )
    await publish_json(
        harness,
        db,
        run,
        stage,
        HANDOFF_SCHEMAS[EvidenceBundle],
        bundle.model_dump(mode="json", by_alias=True),
    )
    return stage


def next_research_lines(views: ProjectViews) -> list[str]:
    return [line for line in views.open_work if line.startswith("next research")]


async def test_a_closed_run_with_a_write_paper_verdict_and_a_candidate_proposes_two_studies(world):
    harness, db, first, second, _ = world
    verdict = {
        "experiment_id": "E1",
        "hypothesis_id": "H1",
        "claim_key": CLAIM,
        "verdict": "supported",
        "gate": "primary",
        "next_step": "write_paper",
    }
    fork = verdict | {"experiment_id": "E1-fork", "next_step": "replicate"}
    candidate = LaneCandidate(
        claim_key="remote_work|burnout|<0",
        confirmation_tier=ConfirmationTier.reserve,
        details={"card": {"id": "C1", "modifier": "site", "level": "north"}},
    )
    await closed_execution(harness, db, first, verdicts=[verdict, fork], candidates=[candidate])

    views = await build_project_views(db, harness.app.state, second)

    lines = next_research_lines(views)
    assert len(lines) == 2  # the fork is not a main verdict
    assert f"proposed from claim {CLAIM}" in lines[0] and "Write up the claim" in lines[0]
    assert "proposed from candidate C1" in lines[1] and "on new data" in lines[1]
    assert all("the researcher picks" in line for line in lines)
    assert "supported" not in " ".join(lines)  # no verdict word reaches a run on the same rows
    assert lines[0] in views.brief  # the brief's open work section lists it


async def test_a_closed_run_with_no_verdict_and_no_candidate_proposes_nothing(world):
    harness, db, first, second, _ = world
    await closed_execution(harness, db, first)

    views = await build_project_views(db, harness.app.state, second)

    assert views is not None and next_research_lines(views) == []
    assert not [r for r in await records_of(db, first) if r.kind == "proposal"]


async def hypothesis_stage(harness, db, run, scans):
    """A completed hypothesis stage run whose primary artifact lists ``scans``."""
    stage = StageRun(
        research_run_id=run.id,
        stage_key="hypothesis",
        engine_key="hypothesis",
        status="COMPLETED",
        finished_at=datetime.now(UTC),
    )
    db.add(stage)
    await db.flush()
    body = {"hypotheses": [], "exploration_scans": scans}
    await publish_json(harness, db, run, stage, HYPOTHESIS_HYPOTHESES, body)
    return stage


def a_scan(digest: str, pairs: int = 12, rows_digest: str = LOCK_SPLIT) -> dict:
    return {
        "scan_id": "scan-1",
        "op": "exposure_scan",
        "args_digest": digest,
        "rows_digest": rows_digest,
        "rows": 300,
        "pairs_tested": pairs,
    }


async def scan_records(db):
    return [
        r
        for r in await records_of(db)
        if r.kind == "test" and r.payload.get("test_kind") == "exposure_scan"
    ]


async def test_a_hypothesis_scan_enters_the_project_record_once_however_often_it_is_read(world):
    harness, db, first, _second, _ = world
    stage = await hypothesis_stage(harness, db, first, [a_scan("a" * 64)])
    await sync_run_status(db, first, stage=stage)
    await backfill_project(db, harness.app.state, first.project_id)
    await db.flush()
    (found,) = await scan_records(db)
    assert found.payload["count"] == 12 and found.rows == LOCK_SPLIT
    assert found.snapshot_sha256 == FIRST_SNAPSHOT and found.payload["stage_key"] == "hypothesis"

    # the same scan again, in a second stage run: a deterministic repeat, one procedure
    again = await hypothesis_stage(harness, db, first, [a_scan("a" * 64)])
    await sync_run_status(db, first, stage=again)
    await backfill_project(db, harness.app.state, first.project_id)
    await db.flush()
    assert len(await scan_records(db)) == 1
    # positive control: a scan with other arguments is another procedure
    other = await hypothesis_stage(harness, db, first, [a_scan("b" * 64, pairs=5)])
    await sync_run_status(db, first, stage=other)
    await backfill_project(db, harness.app.state, first.project_id)
    await db.flush()
    assert sorted(r.payload["count"] for r in await scan_records(db)) == [5, 12]


async def test_the_scan_and_a_screen_are_counted_together_in_two_units_in_every_run(world):
    harness, db, first, _second, _ = world
    await seal(db, first, FIRST_SNAPSHOT)
    stage = await hypothesis_stage(harness, db, first, [a_scan("a" * 64)])
    await sync_run_status(db, first, stage=stage)
    execution = await execution_stage(harness, db, first, screen_tests=46, lock=LOCK_SPLIT)
    await sync_run_status(db, first, stage=execution)
    await backfill_project(db, harness.app.state, first.project_id)
    await db.flush()

    views = await build_project_views(db, harness.app.state, first)
    (screens,) = [t for t in views.tried if t.procedure == "exposure_scan"]
    assert (screens.rows, screens.count, screens.procedures) == (LOCK_SPLIT, 58, 2)
    assert "58 exposure_scan tests in 2 procedures" in views.brief
