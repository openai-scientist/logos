"""The seal: written when the experiment design stage is accepted, tied to the dataset snapshot
and the data card, and handed to later stages."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from logos_contract import EnvelopeEntry, Inputs, Seal, UnsealRequest, result_sha256
from logos_contract.artifacts import DATASET_DATA_CARD
from logos_contract.base import (
    EXECUTION_RESULTS,
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    REVIEW_FINDINGS,
)
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan, Lock
from logos_contract.jobs import JobResult
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.datasets.models import DatasetVersion
from management.research import partitions
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.jobs.models import ResearchSeal, RunnerJob
from management.research.models import ResearchRun, RunArtifact, StageDecision, StageRun
from management.research.orchestrator import _with_run_seal
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

KEYS = ("dataset", "experiment_design", "execution")
ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"} for key in KEYS
}
PIPELINES = {
    "default": [{"stage_key": "experiment_design", "engine": "experiment_design"}],
    "dataset_first": [{"stage_key": key, "engine": key} for key in KEYS[:-1]]
    + [{"stage_key": "execution", "engine": "execution", "loop_back_to": ["experiment_design"]}],
}
ENGINE_KEY = {"X-Service-Key": "test-service-key"}
MASK = "c" * 64
CARD_JSON = {
    "title": "Survey",
    "n_rows": 12,
    "n_columns": 1,
    "source": {"filename": "d.csv", "format": "csv", "sha256": "a" * 64},
    "variables": [
        {
            "name": "x",
            "position": 0,
            "type": "numeric",
            "measure": "scale",
            "measure_source": "code",
            "summary": {"n_valid": 12, "n_missing": 0},
        }
    ],
    "split": {
        "seed": 1,
        "exploration_fraction": 0.5,
        "n_exploration": 6,
        "n_confirmation": 6,
        "mask_sha256": MASK,
    },
}
CARD = json.dumps(CARD_JSON).encode()
SPEC = {
    "plan_sha256": "b" * 64,
    "experiments": [
        {
            "experiment_id": "E1",
            "type": "analysis",
            "hypothesis_ids": ["H1"],
            "datasets": ["D1"],
            "baselines": [],
            "metrics": [],
            "controls": [],
            "plan_section": "## Experiment E1",
            "family": "mean_difference",
            "outcome": ["score"],
            "reference_level": "control",
        }
    ],
}
INDEX = json.dumps({"schema": EXPERIMENT_DESIGN_EXPERIMENT_INDEX} | SPEC).encode()


def _fakes(harness):
    fakes = {
        "dataset": FakeEngine(
            engine_key="dataset",
            stage_keys=["dataset"],
            output_schema=DATASET_DATA_CARD,
            callback_transport=harness.transport,
        ),
        "experiment_design": FakeEngine(
            engine_key="experiment_design",
            stage_keys=["experiment_design"],
            output_schema=EXPERIMENT_DESIGN_EXP_PLAN,
            input_schemas=[DATASET_DATA_CARD, REVIEW_FINDINGS],
            callback_transport=harness.transport,
        ),
        "execution": FakeEngine(
            engine_key="execution",
            stage_keys=["execution"],
            output_schema=EXECUTION_RESULTS,
            input_schemas=[EXPERIMENT_DESIGN_EXP_PLAN, REVIEW_FINDINGS],
            callback_transport=harness.transport,
        ),
    }
    fakes["dataset"].primary_content = CARD
    fakes["experiment_design"].extra_artifacts = [(EXPERIMENT_DESIGN_EXPERIMENT_INDEX, INDEX)]
    return fakes


@pytest.fixture
async def env(tmp_path):
    async with open_harness(tmp_path, engines=ENGINES, pipelines=PIPELINES) as harness:
        fakes = _fakes(harness)
        registry = EngineRegistry(
            {
                key: EngineClient(
                    key,
                    EngineSettings(**ENGINES[key]),
                    transport=httpx.ASGITransport(app=fake.app),
                )
                for key, fake in fakes.items()
            }
        )
        harness.app.state.engines = registry
        harness.engines = registry
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            version = (await upload_dataset(client, session, project["id"])).json()["data"][
                "latest_version"
            ]
            yield harness, client, session, project, version, fakes


async def _stage(harness, run_id, key):
    async with harness.factory() as db:
        return await db.scalar(
            select(StageRun)
            .where(StageRun.research_run_id == UUID(run_id), StageRun.stage_key == key)
            .order_by(StageRun.created_at.desc())
        )


async def _accept(harness, client, session, project, run, fakes, key, expect=200):
    """Open the review gate of stage `key`, approve it and accept the stage; the accept answers
    `expect`."""
    stage = await _stage(harness, run["id"], key)
    await fakes[key].open_review_gate(stage.engine_run_id)
    base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    current = (await client.get(base)).json()["data"]["current_stage"]
    stage_url = f"{base}/stages/{current['stage_run_id']}"
    headers = mutation_headers(session["csrf_token"])
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text
    accepted = await client.post(f"{stage_url}/accept", json={}, headers=headers)
    assert accepted.status_code == expect, accepted.text
    return accepted


async def _sealed_run(env, *, finish=False, expect=200):
    """A run whose dataset and experiment design stages are accepted; the execution stage is
    running, or accepted with `finish`."""
    harness, client, session, project, version, fakes = env
    body = {
        "domains": ["education"],
        "intent": {"kind": "test", "text": "Check whether the school explains exam scores"},
        "problem": "Does the school explain exam scores?",
        "dataset_version_id": version["id"],
    }
    started = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json=body,
        headers=mutation_headers(session["csrf_token"]),
    )
    assert started.status_code == 201, started.text
    run = started.json()["data"]
    await _accept(harness, client, session, project, run, fakes, "dataset")
    accepted = await _accept(
        harness, client, session, project, run, fakes, "experiment_design", expect
    )
    if finish:
        await _accept(harness, client, session, project, run, fakes, "execution")
    return run if expect == 200 else accepted


async def _seals(harness):
    async with harness.factory() as db:
        return list(await db.scalars(select(ResearchSeal).order_by(ResearchSeal.created_at)))


async def test_the_seal_holds_the_hashes_of_the_plan_the_index_the_card_and_the_snapshot(env):
    harness, client, _, project, version, _ = env
    run = await _sealed_run(env)

    (seal,) = await _seals(harness)
    async with harness.factory() as db:
        stored = await db.get(DatasetVersion, UUID(version["id"]))
        artifacts = await db.scalars(
            select(RunArtifact).where(RunArtifact.run_id == UUID(run["id"]))
        )
        by_schema = {a.schema_id: a for a in artifacts}
    case = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")).json()["data"]["case"]

    assert seal.plan_sha256 == by_schema[EXPERIMENT_DESIGN_EXP_PLAN].sha256
    assert seal.spec_sha256 == hashlib.sha256(INDEX).hexdigest()
    assert seal.spec_sha256 == by_schema[EXPERIMENT_DESIGN_EXPERIMENT_INDEX].sha256
    assert seal.card_sha256 == hashlib.sha256(CARD).hexdigest()
    assert seal.snapshot_sha256 == stored.sha256
    assert seal.split_mask_sha256 == MASK
    assert seal.dataset_version_id == stored.id
    assert seal.case_version == case["version"]
    assert seal.confirmatory is True
    assert case["dataset"] == {
        "dataset_version_id": version["id"],
        "snapshot_sha256": stored.sha256,
        "card_sha256": hashlib.sha256(CARD).hexdigest(),
        "storage": "platform",
        "connection_kind": None,
        "fetched_at": None,
        "selection": None,
    }


@pytest.mark.parametrize(
    ("row_mode", "sealed"), [("confirm", True), ("explore", False)]
)  # confirm is the positive control
async def test_an_exploration_round_is_accepted_without_a_seal_and_a_confirming_plan_with_one(
    env, row_mode, sealed
):
    harness, _, _, _, _, fakes = env
    plan = json.dumps({"row_mode": row_mode}).encode()
    fakes["experiment_design"].extra_artifacts.append((HANDOFF_SCHEMAS[AnalysisPlan], plan))
    await _sealed_run(env)

    assert len(await _seals(harness)) == int(sealed)


LOCK = Lock(
    id="lock-1",
    version=1,
    spec_hash="s" * 64,
    program_hash="p" * 64,
    golden_outputs_hash="g" * 64,
    snapshot_version=1,
    split_digest=MASK,
    locked_by="owner",
    locked_at="2026-11-01T00:00:00Z",
)


@pytest.mark.parametrize("unsealed", [False, True])  # False is the positive control
async def test_a_lock_after_an_unseal_of_the_same_run_is_not_confirmatory_and_is_labelled(
    env, unsealed
):
    harness, client, session, project, _, fakes = env
    fakes["experiment_design"].extra_artifacts.append(
        (HANDOFF_SCHEMAS[Lock], LOCK.model_dump_json().encode())
    )
    run = await _sealed_run(env, finish=True)
    if unsealed:
        async with harness.factory() as db:
            db.add(
                EnvelopeUnseal(
                    research_run_id=UUID(run["id"]),
                    lock_id=LOCK.id,
                    unsealed_at=datetime.now(UTC),
                    last_confirmatory_at=datetime.now(UTC),
                    approved_by="owner",
                )
            )
            await db.commit()
    execution = await _stage(harness, run["id"], "execution")
    sent = await client.post(
        f"{PROJECTS}/{project['id']}/runs/{run['id']}/stages/{execution.id}/send-back",
        json={"target_stage_key": "experiment_design", "note": "another hypothesis"},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert sent.status_code == 200, sent.text
    await _accept(harness, client, session, project, run, fakes, "experiment_design")

    first, second = await _seals(harness)
    assert (first.confirmatory, second.confirmatory) == (True, not unsealed)
    assert second.split_mask_sha256 == first.split_mask_sha256
    labelled = fakes["execution"].requests[-1].inputs.prior_unseals
    assert any(run["id"] in p.run_ids for p in labelled) is unsealed


async def _unseal(harness, run_id: str, gate: str) -> None:
    """Hold one confirmatory result of the run's lock and open it with the researcher's approval,
    through the engine routes."""
    stage = await _stage(harness, run_id, "execution")
    async with harness.factory() as db:
        db.add(
            StageDecision(
                stage_run_id=stage.id,
                gate_id=gate,
                action="answer_gate",
                payload={
                    "option_id": "approve",
                    "gate_action": "execution.unseal",
                    "shown_lock_id": LOCK.id,
                    "shown_entry_ids": ["H1-main"],
                },
                actor="user",
                decided_by_user_id=(await db.get(ResearchRun, UUID(run_id))).created_by_user_id,
            )
        )
        await db.commit()
    result = {"id": "H1-main"}
    held = EnvelopeEntry(
        lock_id=LOCK.id,
        spec_hash=LOCK.spec_hash,
        entry_id="H1-main",
        kind="confirmatory",
        job_id="job-1",
        finished_at="2026-11-01T00:00:00.000000Z",
        result=result,
        result_sha256=result_sha256(result),
    )
    asked = UnsealRequest(
        lock_id=LOCK.id,
        spec_hash=LOCK.spec_hash,
        entry_ids=["H1-main"],
        approved_by="user",
        approval_gate_id=gate,
        contract_status={},
    )
    base = f"/api/v1/internal/engines/execution/runs/{stage.id}"
    async with harness.client() as engine:
        posted = await engine.post(
            f"{base}/envelope", json=held.model_dump(mode="json"), headers=ENGINE_KEY
        )
        assert posted.status_code == 200, posted.text
        opened = await engine.post(
            f"{base}/unseal", json=asked.model_dump(mode="json"), headers=ENGINE_KEY
        )
    assert opened.status_code == 200, opened.text


#: The file the second run starts from: the first run's own, the same table saved with other line
#: ends (other bytes, the same data), or a table with another value.
LATER_FILES = {
    "same_file": None,
    "same_data_other_bytes": b"student_id,school,exam_score\r\n1,A,70\r\n2,B,81\r\n",
    "other_data": b"student_id,school,exam_score\n1,A,70\n2,B,99\n",
}


@pytest.mark.parametrize(
    ("unsealed", "chose_every_row", "later_file"),
    [
        (False, False, "same_file"),  # the first is the positive control
        (True, False, "same_file"),
        (True, True, "same_file"),
        (True, False, "same_data_other_bytes"),
        (True, False, "other_data"),  # fresh rows: the seal is taken
    ],
)
async def test_a_confirmatory_seal_is_refused_on_rows_an_unseal_opened_and_taken_on_fresh_ones(
    env, unsealed, chose_every_row, later_file
):
    harness, client, session, project, _, fakes = env
    fakes["experiment_design"].extra_artifacts.append(
        (HANDOFF_SCHEMAS[Lock], LOCK.model_dump_json().encode())
    )
    first = await _sealed_run(env)
    if unsealed:
        await _unseal(harness, first["id"], "ask_user-1")
    await _accept(harness, client, session, project, first, fakes, "execution")
    if chose_every_row:  # the researcher locks the next plan as exploratory, with every row
        fakes["experiment_design"].extra_artifacts.append(
            (HANDOFF_SCHEMAS[AnalysisPlan], json.dumps(EVERY_ROW_PLAN).encode())
        )
    later = env
    if (content := LATER_FILES[later_file]) is not None:
        uploaded = await upload_dataset(
            client, session, project["id"], name="Again", content=content
        )
        later = (*env[:4], uploaded.json()["data"]["latest_version"], env[5])

    refused = unsealed and not chose_every_row and later_file != "other_data"
    second = await _sealed_run(later, expect=409 if refused else 200)

    seals = await _seals(harness)
    if chose_every_row:
        assert [s.confirmatory for s in seals] == [True, False]
    elif refused:
        error = second.json()["error"]
        assert (second.status_code, error["code"], error["reason"]) == (
            409,
            "INVALID_STATE",
            "M05.PARTITION_SPENT",
        )
        assert [s.confirmatory for s in seals] == [True]
        # the cause the refusal carries: the rule, the part and the earlier run
        async with harness.factory() as db:
            run = await db.scalar(select(ResearchRun).where(ResearchRun.id != UUID(first["id"])))
            cause = await partitions.spent_part(db, run, snapshot_sha256=seals[0].snapshot_sha256)
        assert cause.detail() == {
            "rule": "partition_spent",
            "part": "confirmation",
            "run_ids": [first["id"]],
            "count": 1,
        }
    else:
        assert [s.confirmatory for s in seals] == [True, True]


@pytest.mark.parametrize(
    ("unsealed", "bound"), [(False, ["score"]), (True, [])], ids=["sealed", "unsealed"]
)
async def test_a_table_job_of_a_sealed_run_carries_the_outcomes_the_lock_fixed(
    env, unsealed, bound
):
    harness, _, _, _, version, _ = env
    run = await _sealed_run(env)
    if unsealed:  # positive control: the guard lets go with the unseal
        async with harness.factory() as db:
            db.add(
                EnvelopeUnseal(
                    research_run_id=UUID(run["id"]),
                    lock_id="lock-1",
                    unsealed_at=datetime.now(UTC),
                    last_confirmatory_at=datetime.now(UTC),
                    approved_by="user",
                )
            )
            await db.commit()
    stage = await _stage(harness, run["id"], "execution")
    call = {"op": "marginals", "args": {"columns": ["score"]}}
    async with harness.client() as engine:
        sent = await engine.post(
            f"/api/v1/internal/engines/execution/runs/{stage.id}/jobs",
            json=_job(call, version["id"]),  # no outcome named: the stage claims nothing
            headers=ENGINE_KEY,
        )
    assert sent.status_code == 201, sent.text
    async with harness.factory() as db:
        (job,) = (await db.scalars(select(RunnerJob))).all()
    assert job.request["table"]["blind_outcomes"] == bound


CODE = "def analyze(frame):\n    return {}\n"


async def _confirm_job(harness, run_id: str, version_id: str):
    """Commit CODE under the run's lock, then ask for a confirm bundle of it."""
    stage = await _stage(harness, run_id, "execution")
    base = f"/api/v1/internal/engines/execution/runs/{stage.id}"
    result = {"node_id": "node-1", "code_sha256": hashlib.sha256(CODE.encode()).hexdigest()}
    held = EnvelopeEntry(
        lock_id=LOCK.id,
        spec_hash=LOCK.spec_hash,
        entry_id="commit-1",
        kind="commit",
        job_id="job-1",
        finished_at="2026-11-01T00:00:00.000000Z",
        result=result,
        result_sha256=result_sha256(result),
    )
    ask = {
        "kind": "bundle",
        "dataset_version_id": version_id,
        "snapshot_sha256": "a" * 64,
        "bundle": {
            "filename": "d.csv",
            "code": CODE,
            "columns": ["x"],
            "split": {"fractions": {"exploration": 0.5}},
            "purpose": "confirm",
        },
    }
    async with harness.client() as engine:
        posted = await engine.post(
            f"{base}/envelope", json=held.model_dump(mode="json"), headers=ENGINE_KEY
        )
        assert posted.status_code == 200, posted.text
        return await engine.post(f"{base}/jobs", json=ask, headers=ENGINE_KEY)


@pytest.mark.parametrize("opened", [False, True])  # False is the positive control
async def test_a_confirm_bundle_is_refused_on_rows_another_run_opened_after_its_lock(env, opened):
    harness, _, _, _, version, fakes = env
    fakes["experiment_design"].extra_artifacts.append(
        (HANDOFF_SCHEMAS[Lock], LOCK.model_dump_json().encode())
    )
    first = await _sealed_run(env, finish=True)
    second = await _sealed_run(env)  # both locked while the rows were unseen
    if opened:  # the first run's unseal, as the ledger holds it, comes after the second's lock
        async with harness.factory() as db:
            earlier = await db.get(ResearchRun, UUID(first["id"]))
            await partitions.append(
                db,
                earlier,
                part=partitions.CONFIRMATION,
                state="unsealed",
                snapshot_sha256=(await _seals(harness))[0].snapshot_sha256,
                rows=MASK,
            )
            await db.commit()

    sent = await _confirm_job(harness, second["id"], version["id"])

    if opened:
        error = sent.json()  # the engine-internal body carries the cause as ``detail``
        assert (sent.status_code, error["code"]) == (409, "INVALID_STATE")
        assert error["detail"]["rule"] == "partition_spent"
        assert error["detail"]["part"] == "confirmation"
    else:
        assert sent.status_code == 201, sent.text
        async with harness.factory() as db:
            (job,) = (await db.scalars(select(RunnerJob))).all()
        assert job.request["bundle"]["commit_sha256"] == hashlib.sha256(CODE.encode()).hexdigest()


async def test_a_stage_after_experiment_design_gets_the_seal_and_earlier_ones_do_not(env):
    harness, _, _, _, _, fakes = env
    await _sealed_run(env)

    (seal,) = await _seals(harness)
    (request,) = fakes["execution"].requests
    sent = Seal.model_validate(request.inputs.params["seal"])
    assert (sent.seal_id, sent.spec_sha256, sent.confirmatory) == (
        str(seal.id),
        seal.spec_sha256,
        True,
    )
    assert "seal" not in fakes["experiment_design"].requests[0].inputs.params
    assert "seal" not in fakes["dataset"].requests[0].inputs.params


async def test_a_stage_or_pipeline_the_settings_do_not_know_gets_no_seal_and_no_crash(env):
    harness = env[0]
    run = await _sealed_run(env)
    execution = await _stage(harness, run["id"], "execution")
    inputs = Inputs(artifacts=[], params={})
    async with harness.factory() as db:
        stored = await db.get(ResearchRun, UUID(run["id"]))
        unknown_stage = SimpleNamespace(stage_key="not_in_pipeline")
        assert await _with_run_seal(db, harness.app.state, stored, unknown_stage, inputs) is inputs
        stored.pipeline_key = "not_a_pipeline"
        assert await _with_run_seal(db, harness.app.state, stored, execution, inputs) is inputs


async def test_a_seal_is_handed_on_only_while_its_accept_receipt_matches_it(env):
    from management.authority.models import AuthorityReceipt

    harness = env[0]
    run = await _sealed_run(env)
    execution = await _stage(harness, run["id"], "execution")
    inputs = Inputs(artifacts=[], params={})
    (seal,) = await _seals(harness)
    async with harness.factory() as db:
        receipt = await db.get(AuthorityReceipt, seal.receipt_id)
        assert (receipt.subject_type, receipt.subject_id, receipt.outcome) == (
            "research_seal",
            str(seal.id),
            "approved",
        )
        stored = await db.get(ResearchRun, UUID(run["id"]))
        sealed = await _with_run_seal(db, harness.app.state, stored, execution, inputs)
        assert "seal" in sealed.params  # positive control
        row = await db.get(ResearchSeal, seal.id)
        row.plan_sha256 = "f" * 64  # a seal changed after its accept
        await db.flush()
        assert await _with_run_seal(db, harness.app.state, stored, execution, inputs) is inputs


async def test_only_a_person_locks_the_plan_whatever_the_interaction_mode(env):
    from management.core.errors import APIError
    from management.research.orchestrator import accept_stage

    harness, client, session, project, version, fakes = env
    body = {
        "domains": ["education"],
        "intent": {"kind": "test", "text": "Check whether the school explains exam scores"},
        "problem": "Does the school explain exam scores?",
        "dataset_version_id": version["id"],
    }
    headers = mutation_headers(session["csrf_token"])
    started = await client.post(f"{PROJECTS}/{project['id']}/runs", json=body, headers=headers)
    run = started.json()["data"]
    await _accept(harness, client, session, project, run, fakes, "dataset")
    stage = await _stage(harness, run["id"], "experiment_design")
    await fakes["experiment_design"].open_review_gate(stage.engine_run_id)
    base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    current = (await client.get(base)).json()["data"]["current_stage"]
    stage_url = f"{base}/stages/{current['stage_run_id']}"
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text

    for actor in ("pi", "system"):  # the PI in auto mode, and its fallback
        async with harness.factory() as db:
            row = await db.get(StageRun, stage.id)
            with pytest.raises(APIError) as refused:
                await accept_stage(
                    db, harness.app.state, row, selection={}, note=None, actor=actor, user_id=None
                )
            await db.rollback()
        assert (refused.value.status_code, refused.value.reason) == (403, "M05.LOCK_BY_PERSON")
    assert await _seals(harness) == []
    accepted = await client.post(f"{stage_url}/accept", json={}, headers=headers)
    assert accepted.status_code == 200, accepted.text  # the researcher locks it
    assert len(await _seals(harness)) == 1


async def test_a_review_before_lock_policy_holds_the_lock_and_tightens_open_requests(env):
    from tests.helpers.projects import add_member

    harness, client, session, project, version, fakes = env
    body = {
        "domains": ["education"],
        "intent": {"kind": "test", "text": "Check whether the school explains exam scores"},
        "problem": "Does the school explain exam scores?",
        "dataset_version_id": version["id"],
    }
    headers = mutation_headers(session["csrf_token"])
    pid = project["id"]
    started = await client.post(f"{PROJECTS}/{pid}/runs", json=body, headers=headers)
    run = started.json()["data"]
    await _accept(harness, client, session, project, run, fakes, "dataset")
    stage = await _stage(harness, run["id"], "experiment_design")
    await fakes["experiment_design"].open_review_gate(stage.engine_run_id)
    base = f"{PROJECTS}/{pid}/runs/{run['id']}"
    current = (await client.get(base)).json()["data"]["current_stage"]
    stage_url = f"{base}/stages/{current['stage_run_id']}"
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text

    async with harness.client() as rc:
        reviewer = await login(harness, rc, uid="rev", email="rev@example.com")
        await add_member(client, session, pid, "rev@example.com", "reviewer")
        assigned = await client.post(
            f"{base}/review-assignments",
            json={"reviewer_user_id": reviewer["user"]["id"]},
            headers=headers,
        )
        assert assigned.status_code == 201, assigned.text
        review = assigned.json()["data"]

        async def open_policies():
            listed = (await client.get(f"{PROJECTS}/{pid}/approvals?state=open")).json()["data"]
            return [r["policy_version"] for r in listed]

        assert await open_policies() == ["approval-1"]
        settings = f"{PROJECTS}/{pid}/settings/review"
        read = (await client.get(f"{PROJECTS}/{pid}/settings")).json()["data"]["version"]
        saved = await client.patch(
            settings, json={"version": read, "values": {"before_lock": True}}, headers=headers
        )
        assert saved.status_code == 200, saved.text
        # Stricter while the review waits: the open request now answers to the new version.
        tightened = f"project-v{read + 1}"
        assert await open_policies() == [tightened]

        held = await client.post(f"{stage_url}/accept", json={}, headers=headers)
        assert (held.status_code, held.json()["error"]["reason"]) == (409, "M05.REVIEW_REQUIRED")
        assert await _seals(harness) == []

        voted = await rc.post(
            f"{PROJECTS}/{pid}/approvals/{review['approval_request_id']}/votes",
            json={"outcome": "approve", "subject_digest": review["subject_digest"], "version": 2},
            headers=mutation_headers(reviewer["csrf_token"]),
        )
        assert voted.status_code == 200, voted.text
    accepted = await client.post(f"{stage_url}/accept", json={}, headers=headers)
    assert accepted.status_code == 200, accepted.text  # the reviewed plan locks
    assert len(await _seals(harness)) == 1


async def test_a_table_job_is_bound_to_the_runs_split_and_to_the_platforms_unseal_record(env):
    from management.research.jobs.models import RunnerJob

    harness, *_ = env
    run = await _sealed_run(env)
    stage = await _stage(harness, run["id"], "execution")
    rows = {"seed_sha256": "0" * 64, "fractions": {"exploration": 1.0}, "parts": ["exploration"]}
    body = {
        "kind": "table",
        "dataset_version_id": env[4]["id"],
        "snapshot_sha256": "a" * 64,
        "table": {
            "filename": "d.csv",
            "calls": [{"op": "relations", "args": {"rows": rows}}],
            "unsealed": True,  # the stage's word; no unseal was recorded
        },
    }
    path = f"/api/v1/internal/engines/execution/runs/{stage.id}/jobs"
    async with harness.client() as engine:
        sent = await engine.post(path, json=body, headers={"X-Service-Key": "test-service-key"})
    assert sent.status_code == 201, sent.text
    async with harness.factory() as db:
        job = await db.get(RunnerJob, UUID(sent.json()["job_id"]))
    assert (job.request["table"]["split_mask_sha256"], job.request["table"]["unsealed"]) == (
        MASK,
        False,
    )


EVERY_ROW_PLAN = {
    "hypotheses": [
        {"id": "H1", "split_choice": {"kind": "exploratory_all"}},
        {"id": "H2", "split_choice": {"kind": "exploratory_all"}},
    ]
}
OUTSIDE = {"seed_sha256": "0" * 64, "fractions": {"exploration": 1.0}, "parts": ["exploration"]}


def _job(call: dict, version_id: str) -> dict:
    return {
        "kind": "table",
        "dataset_version_id": version_id,
        "snapshot_sha256": "a" * 64,
        "table": {"filename": "d.csv", "calls": [call]},
    }


@pytest.mark.parametrize(
    ("call", "open_seal", "dataset_job"),
    [
        ({"op": "relations", "args": {"rows": OUTSIDE}}, True, None),  # the control
        (
            {"op": "relations", "args": {"rows": {**OUTSIDE, "parts": ["confirmation"]}}},
            False,
            None,
        ),
        ({"op": "relations", "args": {}}, False, None),  # no rows argument: every row
        ({"op": "relations", "args": {"rows": {**OUTSIDE, "parts": ["mystery"]}}}, False, None),
        ({"op": "relations", "args": {"rows": "all"}}, False, None),  # a shape that cannot be read
        # a dataset job that began before the mask cannot have read a part; one after counts
        ({"op": "relations", "args": {"rows": OUTSIDE}}, True, "before"),
        ({"op": "relations", "args": {"rows": OUTSIDE}}, False, "between"),  # after the draw
        ({"op": "relations", "args": {"rows": OUTSIDE}}, False, "after"),
        # no job holds the mask digest: its time is unknown and every dataset job counts
        ({"op": "relations", "args": {"rows": OUTSIDE}}, False, "undrawn"),
    ],
)
async def test_a_plan_that_chose_every_row_is_accepted_only_if_no_confirmation_row_was_read(
    env, call, open_seal, dataset_job
):
    harness, client, session, project, version, fakes = env
    fakes["experiment_design"].extra_artifacts.append(
        (HANDOFF_SCHEMAS[AnalysisPlan], json.dumps(EVERY_ROW_PLAN).encode())
    )
    body = {
        "domains": ["education"],
        "intent": {"kind": "test", "text": "Check whether the school explains exam scores"},
        "problem": "Does the school explain exam scores?",
        "dataset_version_id": version["id"],
    }
    headers = mutation_headers(session["csrf_token"])
    started = await client.post(f"{PROJECTS}/{project['id']}/runs", json=body, headers=headers)
    run = started.json()["data"]
    await _accept(harness, client, session, project, run, fakes, "dataset")
    if dataset_job:
        # a dataset job that reads every row: only its time against the mask decides
        dataset_stage = await _stage(harness, run["id"], "dataset")
        every_row = _job({"op": "relations", "args": {}}, version["id"])
        async with harness.factory() as db:
            card_at = await db.scalar(
                select(RunArtifact.created_at).where(
                    RunArtifact.run_id == UUID(run["id"]),
                    RunArtifact.schema_id == DATASET_DATA_CARD,
                )
            )
            shift = timedelta(
                minutes={"before": -20, "between": -1, "after": 1, "undrawn": -20}[dataset_job]
            )
            if dataset_job != "undrawn":
                # the job that drew the split, as the runner stores it: a table call with a split
                # whose answer holds the mask digest, ten minutes before the card
                drawn = _job(
                    {"op": "complete", "args": {"split": {"seed_sha256": "s" * 64}}},
                    version["id"],
                )
                db.add(
                    RunnerJob(
                        stage_run_id=dataset_stage.id,
                        engine_key="dataset",
                        dataset_version_id=UUID(version["id"]),
                        kind="table",
                        request=drawn,
                        state="finished",
                        result=JobResult(
                            status="done",
                            runner_version="test",
                            table=[{"parts": {"exploration": 5}, "mask_digest": MASK}],
                        ).model_dump(mode="json", by_alias=True),
                        created_at=card_at - timedelta(minutes=10),
                    )
                )
            db.add(
                RunnerJob(
                    stage_run_id=dataset_stage.id,
                    engine_key="dataset",
                    dataset_version_id=UUID(version["id"]),
                    kind="table",
                    request=every_row,
                    state="finished",
                    created_at=card_at + shift,
                )
            )
            await db.commit()
    stage = await _stage(harness, run["id"], "experiment_design")
    path = f"/api/v1/internal/engines/experiment_design/runs/{stage.id}/jobs"
    async with harness.client() as engine:
        sent = await engine.post(path, json=_job(call, version["id"]), headers=ENGINE_KEY)
    assert sent.status_code == 201, sent.text
    await fakes["experiment_design"].open_review_gate(stage.engine_run_id)
    base = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    current = (await client.get(base)).json()["data"]["current_stage"]
    stage_url = f"{base}/stages/{current['stage_run_id']}"
    gate = current["open_gate"]["gate_id"]
    await client.post(f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers)
    accepted = await client.post(f"{stage_url}/accept", json={}, headers=headers)

    seals = await _seals(harness)
    if open_seal:
        assert accepted.status_code == 200, accepted.text
        assert [s.confirmatory for s in seals] == [False]
    else:
        assert accepted.status_code == 409 and seals == []
        assert accepted.json()["error"]["code"] == "SPLIT_CHOICE_TOO_LATE"
