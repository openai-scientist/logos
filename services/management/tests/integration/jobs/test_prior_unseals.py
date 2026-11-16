"""A stage run of experiment design or execution is told which claims earlier runs already unsealed
on the same data: the owner's own runs by id, other owners' runs as a count only, never a result."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_contract import Inputs, Intent
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan, HypothesisSet
from sqlalchemy import select

from management.datasets.models import Dataset, DatasetVersion
from management.identity.models import User
from management.infra.file_store import put_json
from management.projects.models import Project
from management.research.case import new_case
from management.research.jobs.envelope_models import EnvelopeEntryRow, EnvelopeUnseal
from management.research.jobs.prior_unseals import LABELLED_ENGINES, prior_unseals
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.orchestrator import start_research_run, start_stage
from tests.helpers.research import open_pipeline

DESIGN = "experiment_design"
CLAIM = "remote_work|job_satisfaction|>0"
#: A value no request to an engine may show: the estimate of the earlier run.
MARKER = 0.123456789
FILE_SHA = "f" * 64


def plan_body(*claims: str) -> dict:
    plan = AnalysisPlan(
        id="analysis-plan",
        version=1,
        hypotheses=[
            {
                "id": f"H{i}",
                "claim_key": claim,
                "estimand": {"effect_measure": "mean_difference", "summary_measure": "mean"},
                "program": {"population": []},
            }
            for i, claim in enumerate(claims, start=1)
        ],
    )
    return plan.model_dump(mode="json")


def plan_on_columns(claim: str, exposure: str) -> dict:
    plan = AnalysisPlan(
        id="analysis-plan",
        version=1,
        hypotheses=[
            {
                "id": "H1",
                "claim_key": claim,
                "estimand": {"effect_measure": "mean_difference", "summary_measure": "mean"},
                "program": {"population": [], "exposure": [exposure], "outcome": ["JobSat"]},
            }
        ],
    )
    return plan.model_dump(mode="json")


async def give_hypothesis_set(harness, db, run, claim: str, pair: str) -> None:
    """Give a run an accepted hypothesis stage whose one hypothesis reads the columns `pair`."""
    stage = StageRun(
        research_run_id=run.id, stage_key="hypothesis", engine_key="hypothesis", status="ACCEPTED"
    )
    db.add(stage)
    await db.flush()
    body = HypothesisSet(
        id="hypothesis-set",
        version=1,
        hypotheses=[
            {
                "statement": "s",
                "claim_key": claim,
                "pair_key": pair,
                "claim_type": "association",
                "primary": True,
                "contribution_type": "extension",
                "origin": "literature",
            }
        ],
    ).model_dump(mode="json")
    key = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, key, body)
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=stage.id,
            schema_id=HANDOFF_SCHEMAS[HypothesisSet],
            version=1,
            kind="other",
            filename="hypotheses.json",
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )
    await db.flush()


def shows_estimate(value) -> bool:
    return str(MARKER) in json.dumps(value, default=str)


async def version_of(
    db, run, sha: str = FILE_SHA, content_sha: str | None = None
) -> DatasetVersion:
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
        content_sha256=content_sha,
        row_count=1,
        column_names=["a"],
        source_type="upload",
        created_by_user_id=run.created_by_user_id,
    )
    db.add(version)
    await db.flush()
    return version


async def unseal_with_plan(harness, db, run, plan: dict | None) -> None:
    """Give a run an accepted experiment design with `plan` and an unsealed envelope."""
    design = StageRun(
        research_run_id=run.id, stage_key=DESIGN, engine_key=DESIGN, status="ACCEPTED"
    )
    db.add(design)
    await db.flush()
    if plan is not None:
        key = f"runs/{run.id}/{uuid4()}.json"
        stored = await put_json(harness.app.state.file_store, key, plan)
        db.add(
            RunArtifact(
                run_id=run.id,
                stage_run_id=design.id,
                schema_id=HANDOFF_SCHEMAS[AnalysisPlan],
                version=1,
                kind="other",
                filename="plan.json",
                content_type="application/json",
                storage_key=key,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
            )
        )
    db.add(
        EnvelopeEntryRow(
            research_run_id=run.id,
            lock_id="lock-1",
            entry_id="H1-main",
            spec_hash="s" * 64,
            kind="confirmatory",
            job_id="job-1",
            finished_at="2026-11-01T00:00:00.000000Z",
            result={"estimate": MARKER},
            result_sha256="r" * 64,
        )
    )
    db.add(
        EnvelopeUnseal(
            research_run_id=run.id,
            lock_id="lock-1",
            unsealed_at=datetime.now(UTC),
            last_confirmatory_at=datetime.now(UTC),
            approved_by="auto",
        )
    )
    await db.flush()


async def unsealed_run(
    harness, db, source, *, plan: dict | None, sha: str = FILE_SHA, owner=None, content_sha=None
):
    """A completed run of `source`'s project with an accepted plan and an unsealed envelope."""
    run = ResearchRun(
        project_id=source.project_id,
        created_by_user_id=owner or source.created_by_user_id,
        research_case=source.research_case,
        status="completed",
        pipeline_key="default",
        token_budget=1,
        dataset_version_id=(await version_of(db, source, sha, content_sha)).id,
    )
    db.add(run)
    await db.flush()
    await unseal_with_plan(harness, db, run, plan)
    return run


@pytest.fixture
async def world(tmp_path):
    """The owner's first run (completed, plan accepted, unsealed on the file) and a new run of the
    same owner on a version with the same file hash."""
    async with open_pipeline(tmp_path) as (harness, db, first, _stage, fakes):
        first.status = "completed"
        first.dataset_version_id = (await version_of(db, first)).id
        await unseal_with_plan(harness, db, first, plan_body(CLAIM, "b|c|<0"))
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
        second.dataset_version_id = (await version_of(db, second)).id
        await db.flush()
        yield harness, db, first, second, fakes


async def new_stranger(db) -> User:
    stranger = User(email=f"s-{uuid4()}@example.com", email_normalized=f"s-{uuid4()}@example.com")
    db.add(stranger)
    await db.flush()
    return stranger


async def start_design(harness, db, run):
    config = harness.app.state.settings.pipelines["default"][1]
    assert config.engine in LABELLED_ENGINES
    return await start_stage(db, harness.app.state, run, config, inputs=Inputs())


async def test_run_two_is_told_which_claims_run_one_unsealed_and_run_one_is_told_nothing(world):
    harness, db, first, second, fakes = world

    row_one = await start_design(harness, db, first)
    row_two = await start_design(harness, db, second)

    sent_one, sent_two = fakes[DESIGN].requests[-2:]
    assert sent_one.stage_run_id == str(row_one.id) and sent_two.stage_run_id == str(row_two.id)
    assert sent_one.inputs.prior_unseals == []
    assert [(p.claim_key, p.run_ids, p.count) for p in sent_two.inputs.prior_unseals] == [
        ("b|c|<0", [str(first.id)], 1),
        (CLAIM, [str(first.id)], 1),
    ]
    assert "prior_unseals" in row_two.config_snapshot["inputs"]
    assert not row_one.config_snapshot["inputs"]["prior_unseals"]


async def test_the_same_columns_under_another_claim_key_are_told_under_this_runs_key(world):
    harness, db, first, second, fakes = world
    await unsealed_run(harness, db, first, plan=plan_on_columns("work setting|y|>0", "RemoteWork"))
    await give_hypothesis_set(harness, db, second, "remote|y|>0", "remotework|jobsat")
    await start_design(harness, db, second)
    told = {p.claim_key: p.count for p in fakes[DESIGN].requests[-1].inputs.prior_unseals}
    assert told["remote|y|>0"] == 1 and "work setting|y|>0" not in told


async def test_a_hypothesis_stage_accepted_in_the_same_transaction_gives_this_runs_key(world):
    """Accepting the hypothesis stage starts the design stage before anything is written to the
    database, so the design stage must still be told under the key of the set just accepted."""
    harness, db, first, second, fakes = world
    await unsealed_run(harness, db, first, plan=plan_on_columns("work setting|y|>0", "RemoteWork"))
    await give_hypothesis_set(harness, db, second, "remote|y|>0", "remotework|jobsat")
    stage = await db.scalar(
        select(StageRun).where(
            StageRun.research_run_id == second.id,
            StageRun.engine_key == "hypothesis",
            StageRun.status == "ACCEPTED",
        )
    )
    stage.status = "COMPLETED"
    await db.flush()
    stage.status = "ACCEPTED"  # as accept_stage leaves it when it starts the next stage
    told = {p.claim_key: p.count for p in await prior_unseals(db, harness.app.state, second)}
    assert told["remote|y|>0"] == 1 and "work setting|y|>0" not in told


async def test_other_columns_keep_the_key_of_the_earlier_run(world):
    harness, db, first, second, fakes = world
    await unsealed_run(harness, db, first, plan=plan_on_columns("work setting|y|>0", "OrgSize"))
    await give_hypothesis_set(harness, db, second, "remote|y|>0", "remotework|jobsat")
    await start_design(harness, db, second)
    told = {p.claim_key: p.count for p in fakes[DESIGN].requests[-1].inputs.prior_unseals}
    assert told["work setting|y|>0"] == 1 and "remote|y|>0" not in told


async def test_no_estimate_reaches_the_request_and_the_matcher_would_find_one(world):
    harness, db, _first, second, fakes = world

    row = await start_design(harness, db, second)

    sent = fakes[DESIGN].requests[-1]
    wire = sent.to_wire()
    assert not shows_estimate(wire) and not shows_estimate(row.config_snapshot)
    leaked = wire | {"inputs": wire["inputs"] | {"prior_unseals": [{"estimate": MARKER}]}}
    assert shows_estimate(leaked)


async def test_only_unsealed_runs_on_the_same_data_count(world):
    harness, db, first, second, _ = world
    stranger = await new_stranger(db)
    await unsealed_run(harness, db, first, plan=plan_body("x|y|>0"), owner=stranger.id)
    await unsealed_run(harness, db, first, plan=plan_body("o|p|>0"), sha="e" * 64)
    unsealed_not = await unsealed_run(harness, db, first, plan=plan_body("u|v|>0"))
    for unseal in await db.scalars(
        select(EnvelopeUnseal).where(EnvelopeUnseal.research_run_id == unsealed_not.id)
    ):
        await db.delete(unseal)
    await db.flush()

    found = await prior_unseals(db, harness.app.state, second)

    assert sorted(p.claim_key for p in found) == ["b|c|<0", CLAIM, "x|y|>0"]


async def test_a_run_whose_plan_cannot_be_read_is_counted_under_an_empty_key(world):
    harness, db, first, second, _ = world
    missing = await unsealed_run(harness, db, first, plan=None)
    garbled = await unsealed_run(harness, db, first, plan={"hypotheses": "not a plan"})

    found = await prior_unseals(db, harness.app.state, second)

    (empty,) = [p for p in found if p.claim_key == ""]
    assert sorted(empty.run_ids) == sorted([str(missing.id), str(garbled.id)]) and empty.count == 2
    assert {p.claim_key for p in found} == {"", "b|c|<0", CLAIM}


async def test_a_run_without_a_dataset_is_told_nothing(world):
    harness, db, _first, second, _ = world
    second.dataset_version_id = None

    assert await prior_unseals(db, harness.app.state, second) == []


async def test_a_file_saved_again_counts_by_its_content_hash_and_a_changed_cell_does_not(world):
    harness, db, first, second, _ = world
    content = "c" * 64
    saved_again = await unsealed_run(
        harness, db, first, plan=plan_body("r|s|>0"), sha="d" * 64, content_sha=content
    )
    await unsealed_run(
        harness, db, first, plan=plan_body("t|u|>0"), sha="e" * 64, content_sha="9" * 64
    )
    (await db.get(DatasetVersion, second.dataset_version_id)).content_sha256 = content
    await db.flush()

    found = await prior_unseals(db, harness.app.state, second)

    assert sorted(p.claim_key for p in found) == ["b|c|<0", CLAIM, "r|s|>0"]
    (again,) = [p for p in found if p.claim_key == "r|s|>0"]
    assert again.run_ids == [str(saved_again.id)] and again.content_sha256 == content


async def test_another_owners_run_on_a_saved_again_copy_counts_and_a_changed_cell_does_not(world):
    harness, db, first, second, _ = world
    content = "c" * 64
    stranger = await new_stranger(db)
    other = await unsealed_run(
        harness,
        db,
        first,
        plan=plan_body(CLAIM),
        sha="d" * 64,
        content_sha=content,
        owner=stranger.id,
    )
    await unsealed_run(
        harness,
        db,
        first,
        plan=plan_body("t|u|>0"),
        sha="e" * 64,
        content_sha="9" * 64,
        owner=stranger.id,
    )
    (await db.get(DatasetVersion, second.dataset_version_id)).content_sha256 = content
    await db.flush()

    found = await prior_unseals(db, harness.app.state, second)

    assert sorted(p.claim_key for p in found) == ["b|c|<0", CLAIM]
    (shared,) = [p for p in found if p.claim_key == CLAIM]
    assert (shared.count, shared.other_owner_count, shared.run_ids) == (2, 1, [str(first.id)])
    (own_only,) = [p for p in found if p.claim_key == "b|c|<0"]
    assert (own_only.count, own_only.other_owner_count) == (1, 0)
    assert str(other.id) not in json.dumps([p.model_dump(mode="json") for p in found])


async def test_a_claim_only_other_owners_unsealed_is_counted_without_any_id(world):
    harness, db, first, second, _ = world
    stranger = await new_stranger(db)
    await unsealed_run(harness, db, first, plan=plan_body("x|y|>0"), owner=stranger.id)

    found = await prior_unseals(db, harness.app.state, second)

    (only,) = [p for p in found if p.claim_key == "x|y|>0"]
    assert (only.run_ids, only.count, only.other_owner_count) == ([], 1, 1)


async def test_the_request_to_the_engine_holds_no_other_owner_id_email_or_run_id(world):
    harness, db, first, second, fakes = world
    stranger = await new_stranger(db)
    other = await unsealed_run(harness, db, first, plan=plan_body("x|y|>0"), owner=stranger.id)

    await start_design(harness, db, second)

    wire = fakes[DESIGN].requests[-1].to_wire()
    planted = [str(stranger.id), stranger.email, str(other.id)]
    text = json.dumps(wire, default=str)
    assert "x|y|>0" in text
    assert not any(value in text for value in planted)
    # Positive control: a list that carried the run id would show it.
    leaked = wire | {"inputs": wire["inputs"] | {"prior_unseals": [{"run_ids": [str(other.id)]}]}}
    assert str(other.id) in json.dumps(leaked, default=str)
