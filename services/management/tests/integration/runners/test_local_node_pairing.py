"""A signed-in Local Node signs releases and holds results for review."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN, PLATFORM_DATASET
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    Lock,
    content_hash,
)
from pydantic import SecretStr
from sqlalchemy import select

from management.core.engine_settings import PipelineStage
from management.datasets.models import DatasetVersion
from management.research.engines.client import EngineClient
from management.research.jobs.models import RunnerJob
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.runners.models import RunnerRelease
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import open_pipeline, seed_artifact
from tests.helpers.runners import (
    CLAIM,
    DATASETS,
    ENGINE_KEY,
    INTERNAL_RUNNER,
    RUNNER_KEY,
    add_runner,
    bearer,
    registration,
)

NODE_ID = str(uuid4())
SNAPSHOT = "b" * 64
TOKEN = "legacy-code-paired-runner"


COUNT = (1, {"rounded_rows": 20, "rounding_step": 10}, [{"rows": 20, "rounding_step": 10}])
BANDS = (
    2,
    {"family": "missingness_band", "bands": ["lt_5", "5_20", "gt_20"]},
    [{"missing_bands": ["lt_5", "5_20", "gt_20"]}],
)


def signed_result(
    key: Ed25519PrivateKey,
    job_id: str,
    project_id: str,
    version_id: str,
    previous: str,
    released: tuple[int, dict, list] = COUNT,
) -> dict:
    """What the Rust Node sends: compact serde JSON of the receipt body, signed with its key."""
    version, result, table = released
    release_id = hashlib.sha256(f"logos-local-release/v1\0{NODE_ID}\0{job_id}".encode()).hexdigest()
    body = {
        "version": version,
        "release_id": release_id,
        "node_id": NODE_ID,
        "job": {
            "job_id": job_id,
            "project_id": project_id,
            "dataset_version_id": version_id,
            "snapshot_sha256": SNAPSHOT,
            "stage": "dataset",
            "row_scope": "whole",
            "request_sha256": "c" * 64,
        },
        "runtime_sha256": "d" * 64,
        "result": result,
        "previous_hash": previous,
    }
    body_json = json.dumps(body, separators=(",", ":"))
    signature = key.sign(b"logos-local-node/receipt/v1\0" + body_json.encode()).hex()
    return {
        "status": "done",
        "runner_version": "local-node/0.1.0",
        "table": table,
        "receipt": {"body_json": body_json, "signature": signature},
    }


@pytest.fixture
async def paired(tmp_path):
    """A run whose dataset a legacy signed Local Node registered, and its key and token."""
    async with open_pipeline(tmp_path) as (harness, db, run, stage, _):
        harness.app.state.settings.runner_service_key = SecretStr("runner-service-key-for-tests")
        harness.app.state.settings.job_long_poll_seconds = 0
        key = Ed25519PrivateKey.generate()
        runner = await add_runner(db, run.project_id, run.created_by_user_id, TOKEN)
        runner.public_key = key.public_key().public_bytes_raw().hex()
        runner.node_id = NODE_ID
        runner.node_version = "local-node/0.1.0"
        runner.ledger_base_hash = "genesis"
        runner.ledger_base_sequence = 0
        await db.commit()
        async with harness.client() as client:
            token = TOKEN
            registered = (
                await client.post(
                    DATASETS,
                    json=registration(sha256=SNAPSHOT),
                    headers=bearer(token),
                )
            )
            assert registered.status_code == 201, registered.text
            registered = registered.json()
            await login(harness, client, uid="owner", email="owner@example.com")
            listed = await client.get(f"{PROJECTS}/{run.project_id}/runners")
            assert listed.status_code == 200
            assert listed.json()["data"][0]["connection"] == "pairing_code"
        version_id = registered["dataset_version_id"]
        run.dataset_version_id = UUID(version_id)
        await db.commit()
        yield SimpleNamespace(
            harness=harness,
            db=db,
            run=run,
            stage=stage,
            key=key,
            token=token,
            version_id=version_id,
        )


async def _claimed_job(env, client) -> str:
    sent = await client.post(
        f"/api/v1/internal/engines/{env.stage.engine_key}/runs/{env.stage.id}/jobs",
        json={
            "kind": "table",
            "dataset_version_id": env.version_id,
            "snapshot_sha256": SNAPSHOT,
            "table": {"filename": "d.csv", "calls": [{"op": "hash"}]},
        },
        headers=ENGINE_KEY,
    )
    assert sent.status_code == 201, sent.text
    claimed = await client.post(CLAIM, headers=bearer(env.token))
    assert claimed.status_code == 200 and claimed.json()["engine_key"] == env.stage.engine_key
    return claimed.json()["job_id"]


async def test_a_signed_release_is_chained_acknowledged_once_and_listed(paired) -> None:
    async with paired.harness.client() as client:
        job_id = await _claimed_job(paired, client)
        url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
        project_id = str(paired.run.project_id)

        unsigned = {"status": "done", "runner_version": "x", "table": [{"rows": 20}]}
        refused = await client.post(url, json=unsigned, headers=bearer(paired.token))
        assert refused.status_code == 422 and refused.json()["code"] == "RECEIPT_REQUIRED"

        forged = signed_result(
            Ed25519PrivateKey.generate(), job_id, project_id, paired.version_id, "genesis"
        )
        refused = await client.post(url, json=forged, headers=bearer(paired.token))
        assert refused.status_code == 422 and refused.json()["code"] == "RECEIPT_INVALID"

        wrong_chain = signed_result(paired.key, job_id, project_id, paired.version_id, "e" * 64)
        refused = await client.post(url, json=wrong_chain, headers=bearer(paired.token))
        assert refused.status_code == 409 and refused.json()["code"] == "LEDGER_OUT_OF_ORDER"

        good = signed_result(paired.key, job_id, project_id, paired.version_id, "genesis")
        done = await client.post(url, json=good, headers=bearer(paired.token))
        assert done.status_code == 200, done.text
        ack = done.json()["ack"]
        assert ack["sequence"] == 1

        # The acknowledgement was lost: the same release returns the same acknowledgement.
        again = await client.post(url, json=good, headers=bearer(paired.token))
        assert again.status_code == 200 and again.json()["ack"] == ack

        head = await client.get(f"{INTERNAL_RUNNER}/releases/head", headers=bearer(paired.token))
        assert head.json() == {"sequence": 1, "entry_hash": ack["entry_hash"]}

        rows = list(await paired.db.scalars(select(RunnerRelease)))
        assert len(rows) == 1 and rows[0].result == {"table": [{"rows": 20, "rounding_step": 10}]}
        # The ledger hash matches what the Node computes over its stored receipt.
        signature = ",".join(str(b) for b in bytes.fromhex(good["receipt"]["signature"]))
        stored = '{"body":' + good["receipt"]["body_json"] + ',"signature":[' + signature + "]}"
        assert ack["entry_hash"] == hashlib.sha256(stored.encode()).hexdigest()


async def test_missingness_bands_are_released_as_receipt_v2_and_nothing_else(paired) -> None:
    async with paired.harness.client() as client:
        job_id = await _claimed_job(paired, client)
        url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
        args = (paired.key, job_id, str(paired.run.project_id), paired.version_id, "genesis")
        _, result, table = BANDS
        forged = [
            # a band outside the fixed vocabulary, or an exact share, cannot pass as a band
            (2, result | {"bands": ["lt_5", "0.0833"]}, [{"missing_bands": ["lt_5", "0.0833"]}]),
            # a column name may never travel with a band
            (2, result | {"columns": ["age"]}, table),
            # bands cannot be signed as a count receipt, nor a count as bands
            (1, result, table),
            (2, COUNT[1], COUNT[2]),
            # the table must be rebuilt from the signed result alone
            (2, result, [{"missing_bands": ["gt_20", "gt_20", "gt_20"]}]),
        ]
        for released in forged:
            refused = await client.post(
                url, json=signed_result(*args, released=released), headers=bearer(paired.token)
            )
            assert refused.status_code == 422, released
            assert refused.json()["code"] == "RECEIPT_INVALID", released

        done = await client.post(
            url, json=signed_result(*args, released=BANDS), headers=bearer(paired.token)
        )
        assert done.status_code == 200, done.text
        assert done.json()["ack"]["sequence"] == 1
        rows = list(await paired.db.scalars(select(RunnerRelease)))
        assert len(rows) == 1 and rows[0].result == {"table": table}


@pytest.mark.parametrize(
    "released",
    [
        (
            2,
            {
                "family": "distribution_band",
                "columns": [{"shape": "right_skewed", "tails": "heavy"}],
            },
            [{"distribution": [{"shape": "right_skewed", "tails": "heavy"}]}],
        ),
        (
            2,
            {"family": "rank_correlation", "rho_hundredths": -42, "n": 220, "rounding_step": 10},
            [{"rho_hundredths": -42, "n": 220, "rounding_step": 10}],
        ),
    ],
)
async def test_relation_families_are_released_only_as_labels_and_rounded_numbers(
    paired, released
) -> None:
    async with paired.harness.client() as client:
        job_id = await _claimed_job(paired, client)
        url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
        args = (paired.key, job_id, str(paired.run.project_id), paired.version_id, "genesis")
        version, result, table = released
        if result["family"] == "rank_correlation":
            forged_results = [
                result | {"rho_hundredths": -0.42},  # an exact coefficient
                result | {"rho_hundredths": 101},
                result | {"n": 227},  # a count not rounded to 10
                result | {"n": 90},  # fewer pairs than the floor
                result | {"columns": ["age", "score"]},
            ]
        else:
            forged_results = [
                result | {"columns": [{"shape": "skewness 1.7", "tails": "heavy"}]},
                result | {"columns": [{"shape": "symmetric", "tails": "heavy", "q50": 3}]},
                result | {"columns": []},
            ]
        for forged in forged_results:
            refused = await client.post(
                url,
                json=signed_result(*args, released=(version, forged, table)),
                headers=bearer(paired.token),
            )
            assert refused.status_code == 422, forged
            assert refused.json()["code"] == "RECEIPT_INVALID", forged
        done = await client.post(
            url, json=signed_result(*args, released=released), headers=bearer(paired.token)
        )
        assert done.status_code == 200, done.text
        rows = list(await paired.db.scalars(select(RunnerRelease)))
        assert len(rows) == 1 and rows[0].result == {"table": table}


async def test_a_result_held_for_review_waits_and_is_not_handed_out_again(paired) -> None:
    async with paired.harness.client() as client:
        job_id = await _claimed_job(paired, client)
        held = await client.post(
            f"{INTERNAL_RUNNER}/jobs/{job_id}/review",
            json={"state": "pending"},
            headers=bearer(paired.token),
        )
        assert held.status_code == 200, held.text
        state = await client.get(
            f"/api/v1/internal/engines/{paired.stage.engine_key}/runs/{paired.stage.id}/jobs/{job_id}",
            headers=ENGINE_KEY,
        )
        assert state.json()["waiting"] == "node_review"

        # Even past the claim margin, a held job is not reclaimed.
        paired.harness.app.state.settings.job_claim_margin_seconds = 0
        job = await paired.db.get(RunnerJob, UUID(job_id))
        job.claimed_at = datetime.now(UTC) - timedelta(days=1)
        await paired.db.commit()
        assert (await client.post(CLAIM, headers=bearer(paired.token))).status_code == 204

        rejected = {"status": "not_computed", "error": "disclosure", "runner_version": "x"}
        done = await client.post(
            f"{INTERNAL_RUNNER}/jobs/{job_id}/result", json=rejected, headers=bearer(paired.token)
        )
        assert done.status_code == 200 and done.json()["state"] == "finished"
        await login(paired.harness, client, uid="owner", email="owner@example.com")
        reviews = await client.get(
            f"{PROJECTS}/{paired.run.project_id}/runs/{paired.run.id}/local-node-reviews"
        )
        assert reviews.json()["data"][0]["review_state"] == "resolved"


async def test_run_local_node_reviews_are_scoped_durable_and_safe_to_retry(paired) -> None:
    project_id = str(paired.run.project_id)
    runs_url = f"{PROJECTS}/{project_id}/runs"
    first_url = f"{runs_url}/{paired.run.id}/local-node-reviews"
    node_headers = bearer(paired.token)
    async with paired.harness.client() as node, paired.harness.client() as web:
        await login(paired.harness, web, uid="owner", email="owner@example.com")
        first_job = await _claimed_job(paired, node)
        assert (await web.get(first_url)).json()["data"] == []
        first_hold = f"{INTERNAL_RUNNER}/jobs/{first_job}/review"
        assert (await web.post(first_hold, json={"state": "pending"})).status_code == 401
        for _ in range(2):
            held = await node.post(first_hold, json={"state": "pending"}, headers=node_headers)
            assert held.json() == {"job_id": first_job, "review_state": "pending"}
        pending = {
            "job_id": first_job,
            "dataset_version_id": paired.version_id,
            "stage_run_id": str(paired.stage.id),
            "review_state": "pending",
        }
        first = await web.get(first_url, params={"stage_run_id": str(paired.stage.id)})
        assert first.status_code == 200
        assert first.headers["cache-control"] == "no-store"
        assert first.json()["data"] == [pending]

        # Projects can only have one active run. Stop the first while the Node still
        # holds its result, then start a successor on the very same dataset and Node.
        paired.run.status = "stopped"
        paired.stage.status = "STOPPED"
        await paired.db.flush()
        second_run = ResearchRun(
            project_id=paired.run.project_id,
            dataset_version_id=UUID(paired.version_id),
            created_by_user_id=paired.run.created_by_user_id,
            research_case=paired.run.research_case,
            status="running",
            token_budget=paired.run.token_budget,
        )
        paired.db.add(second_run)
        await paired.db.flush()
        second_stage = StageRun(
            research_run_id=second_run.id,
            stage_key=paired.stage.stage_key,
            engine_key=paired.stage.engine_key,
            status="RUNNING",
        )
        paired.db.add(second_stage)
        await paired.db.commit()
        second_url = f"{runs_url}/{second_run.id}/local-node-reviews"
        assert (await web.get(second_url)).json()["data"] == []
        wrong_stage = await web.get(first_url, params={"stage_run_id": str(second_stage.id)})
        assert wrong_stage.json()["data"] == []

        second_job = await _claimed_job(
            SimpleNamespace(stage=second_stage, version_id=paired.version_id, token=paired.token),
            node,
        )
        second_pending = pending | {"job_id": second_job, "stage_run_id": str(second_stage.id)}
        second_hold = f"{INTERNAL_RUNNER}/jobs/{second_job}/review"
        assert (
            await node.post(second_hold, json={"state": "pending"}, headers=node_headers)
        ).status_code == 200

        async with paired.harness.client() as reconnected:
            await login(paired.harness, reconnected, uid="owner", email="owner@example.com")
            assert (await reconnected.get(first_url)).json()["data"] == [pending]
            assert (await reconnected.get(second_url)).json()["data"] == [second_pending]

            result_url = f"{INTERNAL_RUNNER}/jobs/{second_job}/result"
            result = signed_result(paired.key, second_job, project_id, paired.version_id, "genesis")
            refused = await node.post(
                result_url,
                json={key: value for key, value in result.items() if key != "receipt"},
                headers=node_headers,
            )
            assert refused.status_code == 422
            assert (await reconnected.get(second_url)).json()["data"] == [second_pending]
            approved = await node.post(result_url, json=result, headers=node_headers)
            assert approved.status_code == 200, approved.text
            retry = await node.post(result_url, json=result, headers=node_headers)
            assert retry.status_code == 200 and retry.json() == approved.json()
            assert (
                await node.post(second_hold, json={"state": "pending"}, headers=node_headers)
            ).status_code == 409
            assert (await reconnected.get(second_url)).json()["data"] == [
                second_pending | {"review_state": "resolved"}
            ]
            assert (await reconnected.get(first_url)).json()["data"] == [pending]

    async with paired.harness.client() as stranger:
        assert (await stranger.get(second_url)).status_code == 401
        await login(paired.harness, stranger, uid="stranger", email="stranger@example.com")
        assert (await stranger.get(second_url)).status_code == 404


async def test_dataset_review_events_replay_and_resolve_multiple_jobs(paired) -> None:
    engines = paired.harness.app.state.settings.engines
    engines["dataset"] = engines[paired.stage.engine_key]
    paired.stage.stage_key = paired.stage.engine_key = paired.run.current_stage_key = "dataset"
    await paired.db.commit()
    base = f"{PROJECTS}/{paired.run.project_id}/runs/{paired.run.id}/events"
    headers = bearer(paired.token)
    async with paired.harness.client() as node, paired.harness.client() as web:
        await login(paired.harness, web, uid="owner", email="owner@example.com")
        first = await _claimed_job(paired, node)
        second = await _claimed_job(paired, node)
        for job in (first, first, second):
            hold = await node.post(
                f"{INTERNAL_RUNNER}/jobs/{job}/review", json={"state": "pending"}, headers=headers
            )
            assert hold.status_code == 200, hold.text
        rejected = {"status": "not_computed", "error": "disclosure", "runner_version": "x"}
        for job in (first, second):
            result = await node.post(
                f"{INTERNAL_RUNNER}/jobs/{job}/result", json=rejected, headers=headers
            )
            assert result.status_code == 200, result.text

        history = (await web.get(base)).json()["data"]
        events = [event for event in history if event["type"] == "dataset.local_node_review"]
        assert [(e["payload"]["job_id"], e["payload"]["pending"]) for e in events] == [
            (first, True),
            (second, True),
            (first, True),
            (second, False),
        ]
        assert all(e["stage_run_id"] == str(paired.stage.id) for e in events)
        assert events[-1]["payload"] == {
            "job_id": second,
            "dataset_version_id": paired.version_id,
            "review_state": "resolved",
            "pending": False,
        }
        # A terminal run gives ASGI a finite SSE response, including replay from a saved cursor.
        paired.run.status = "stopped"
        await paired.db.commit()
        replay = await web.get(f"{base}/stream", headers={"Last-Event-ID": str(events[-2]["seq"])})
        assert replay.status_code == 200
        assert "text/event-stream" in replay.headers["content-type"]
        assert f"id: {events[-1]['seq']}\n" in replay.text
        assert f"id: {events[-2]['seq']}\n" not in replay.text
        assert "event: run-ended" in replay.text


@pytest.mark.parametrize("start", ["accept", "rerun", "redo", "foreign_pin", "no_pin", "upload"])
async def test_accept_design_and_rerun_execution_claim_jobs_and_resolve_signed_results(
    paired, start
):
    app = paired.harness.app.state
    bundle_schema = HANDOFF_SCHEMAS[EvidenceBundle]

    def add_engine(fake):
        key = fake.engine_key
        settings = app.settings.engines[key] = app.settings.engines["experiment_design"]
        app.settings.pipelines["default"].append(PipelineStage(stage_key=key, engine=key))
        app.engines.clients[key] = EngineClient(
            key, settings, transport=httpx.ASGITransport(app=fake.app)
        )

    execution = FakeEngine(
        engine_key="execution",
        stage_keys=["execution"],
        output_schema=bundle_schema,
        input_schemas=[
            EXPERIMENT_DESIGN_EXP_PLAN,
            HANDOFF_SCHEMAS[DatasetSnapshot],
            HANDOFF_SCHEMAS[AnalysisPlan],
            HANDOFF_SCHEMAS[Lock],
            PLATFORM_DATASET,
        ],
        callback_transport=paired.harness.transport,
    )
    add_engine(execution)
    if start == "redo":
        writing = FakeEngine(
            engine_key="writing",
            stage_keys=["writing"],
            input_schemas=[bundle_schema],
            callback_transport=paired.harness.transport,
        )
        add_engine(writing)
    fixture = json.loads(
        (Path(__file__).parents[2] / "fakes" / "execution_release_receipts.json").read_text(
            encoding="utf-8"
        )
    )
    rust_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(fixture["public_key"]))
    snapshot = DatasetSnapshot(
        id="snapshot",
        version=1,
        sources=[{"role": "primary", "sha256": SNAPSHOT, "dataset_version_id": paired.version_id}],
    )
    program = {
        "experiment_id": "H1-main",
        "plan_section": "analysis",
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": [],
        "controls": [],
    }
    plan = AnalysisPlan(
        id="plan",
        version=1,
        pinned={snapshot.id: content_hash(snapshot)},
        hypotheses=[{"id": "H1", "program": program}],
    )
    lock = Lock(
        id="lock",
        version=1,
        spec_hash=content_hash(plan),
        program_hash="a" * 64,
        golden_outputs_hash="a" * 64,
        snapshot_version=1,
        split_digest="a" * 64,
        locked_by="owner",
        locked_at="2026-11-20T00:00:00Z",
    )
    design = StageRun(
        research_run_id=paired.run.id,
        stage_key="experiment_design",
        engine_key="experiment_design",
        status="COMPLETED",
        config_snapshot={},
    )
    paired.stage.status = "ACCEPTED"
    paired.run.current_stage_key = design.stage_key
    paired.db.add(design)
    await paired.db.commit()
    run_id = str(paired.run.id)
    artifacts = [(EXPERIMENT_DESIGN_EXP_PLAN, b"{}")] + [
        (HANDOFF_SCHEMAS[type(obj)], obj.model_dump_json().encode())
        for obj in (snapshot, plan, lock)
    ]
    for schema, content in artifacts:
        saved = await seed_artifact(paired.harness, run_id, body=content)
        artifact = await paired.db.get(RunArtifact, UUID(saved["id"]))
        artifact.stage_run_id = design.id
        artifact.schema_id = schema
        artifact.version = 1
        if schema == EXPERIMENT_DESIGN_EXP_PLAN:
            design.config_snapshot = {"published_artifact_id": saved["id"]}
    await paired.db.commit()

    project_id = str(paired.run.project_id)
    runners_url = f"{PROJECTS}/{project_id}/runners"
    run_url = f"{PROJECTS}/{project_id}/runs/{run_id}"
    reviews_url = f"{run_url}/local-node-reviews"
    manifest = {
        "contract_version": "1",
        "node_version": "0.1.0",
        "families": [
            {"family": "execution_prelude", "kind": "execution", "scopes": ["whole"]},
            {"family": "analysis_program", "kind": "execution", "scopes": ["confirmation"]},
        ],
        "floors": {"min_cell": 5, "k_min": 5},
        "isolation": "appcontainer",
        "runtime_pin_sha256": "a" * 64,
    }
    node_headers = bearer(paired.token)
    async with paired.harness.client() as client:
        session = await login(paired.harness, client, uid="owner", email="owner@example.com")
        headers = mutation_headers(session["csrf_token"])
        registered = await client.put(
            f"{INTERNAL_RUNNER}/capabilities", json=manifest, headers=node_headers
        )
        assert registered.status_code == 204, registered.text
        other_project = await create_project(client, session)
        other_token = "another-project-runner"
        await add_runner(
            paired.db, UUID(other_project["id"]), paired.run.created_by_user_id, other_token
        )
        other = await client.post(DATASETS, json=registration(), headers=bearer(other_token))
        assert other.status_code == 201, other.text
        other_version = other.json()["dataset_version_id"]
        if start == "foreign_pin":
            # Emulate a stale foreign binding in a stored run, which run creation itself refuses.
            paired.run.dataset_version_id = UUID(other_version)
        elif start == "no_pin":
            paired.run.dataset_version_id = None
        elif start == "upload":
            uploaded = await upload_dataset(client, session, project_id)
            assert uploaded.status_code == 201, uploaded.text
            paired.run.dataset_version_id = UUID(uploaded.json()["data"]["latest_version"]["id"])
        await paired.db.commit()
        version = await paired.db.get(DatasetVersion, UUID(paired.version_id))
        replacement = await client.post(
            DATASETS,
            json=registration(dataset_id=str(version.dataset_id), sha256="e" * 64),
            headers=node_headers,
        )
        assert replacement.status_code == 201, replacement.text
        accepted = await client.post(
            f"{run_url}/stages/{design.id}/accept", json={}, headers=headers
        )
        assert accepted.status_code == 200, accepted.text
        stage_id = accepted.json()["data"]["next_stage_run_id"]
        if start in {"foreign_pin", "no_pin", "upload"}:
            (request,) = execution.requests
            assert "dataset" not in request.inputs.params
            files = [ref for ref in request.inputs.artifacts if ref.schema_id == PLATFORM_DATASET]
            assert len(files) == (1 if start == "upload" else 0)
            assert (await client.post(CLAIM, headers=node_headers)).status_code == 204
            return
        if start in {"rerun", "redo"}:
            # Historical attempts have artifacts and a lock but no Execution dataset metadata.
            async with paired.harness.factory() as db:
                old = await db.get(StageRun, UUID(stage_id))
                inputs = old.config_snapshot["inputs"]
                params = {k: v for k, v in inputs["params"].items() if k != "dataset"}
                old.config_snapshot = {
                    **old.config_snapshot,
                    "inputs": {**inputs, "params": params},
                }
                await db.commit()
        if start == "rerun":
            (engine_run_id,) = execution.states
            await execution.fail(engine_run_id, "internal_error", "Failed")
            manifest["runtime_pin_sha256"] = "f" * 64
            refreshed = await client.put(
                f"{INTERNAL_RUNNER}/capabilities", json=manifest, headers=node_headers
            )
            assert refreshed.status_code == 204, refreshed.text
            retried = await client.post(
                f"{run_url}/stages/{stage_id}/rerun", json={"fresh": True}, headers=headers
            )
            assert retried.status_code == 200, retried.text
            stage_id = retried.json()["data"]["new_stage_run_id"]
        elif start == "redo":
            (engine_run_id,) = execution.states
            await execution.publish(engine_run_id)
            execution_url = f"{run_url}/stages/{stage_id}"
            accepted = await client.post(f"{execution_url}/accept", json={}, headers=headers)
            assert accepted.status_code == 200, accepted.text
            (writing_run_id,) = writing.states
            await writing.fail(writing_run_id, "VALIDATION_ERROR", "The result package is blocked")
            refused = await client.post(f"{execution_url}/rerun", json={}, headers=headers)
            assert refused.status_code == 409, refused.text
            sent_back = await client.post(
                f"{execution_url}/send-back",
                json={"target_stage_key": "execution", "mode": "redo"},
                headers=headers,
            )
            assert sent_back.status_code == 200, sent_back.text
            stage_id = sent_back.json()["data"]["new_stage_run_id"]

        request = execution.requests[-1]
        info = request.inputs.params["dataset"]
        assert request.stage_run_id == stage_id
        assert info["storage"] == "local" and info["signed_local_node"] is True
        assert info["dataset_version_id"] == paired.version_id
        assert info["sha256"] == SNAPSHOT
        assert info["runner_capabilities"]["runtime_pin_sha256"] == manifest["runtime_pin_sha256"]
        async with paired.harness.factory() as db:
            row = await db.get(StageRun, UUID(stage_id))
            assert row.config_snapshot["inputs"]["params"]["dataset"] == info
        refs = {ref.schema_id: ref.download_url for ref in request.inputs.artifacts}
        assert PLATFORM_DATASET not in refs
        ask = {"op": "prelude", "filename": info["original_filename"], "min_cell": 5}
        for field, obj in (("snapshot", snapshot), ("plan", plan), ("lock", lock)):
            downloaded = await client.get(refs[HANDOFF_SCHEMAS[type(obj)]], headers=ENGINE_KEY)
            assert downloaded.status_code == 200, downloaded.text
            assert type(obj).model_validate_json(downloaded.content) == obj
            ask[field] = downloaded.json()
        jobs_url = f"/api/v1/internal/engines/execution/runs/{stage_id}/jobs"
        base = {
            "kind": "execution",
            "dataset_version_id": info["dataset_version_id"],
            "snapshot_sha256": info["sha256"],
        }
        wrong_version = await client.post(
            jobs_url,
            json=base | {"dataset_version_id": other_version, "execution": ask},
            headers=ENGINE_KEY,
        )
        assert wrong_version.status_code == 409, wrong_version.text
        assert wrong_version.json()["code"] == "JOB_DATASET_MISMATCH"
        wrong_hash = await client.post(
            jobs_url,
            json=base | {"snapshot_sha256": "e" * 64, "execution": ask},
            headers=ENGINE_KEY,
        )
        assert wrong_hash.status_code == 409, wrong_hash.text
        assert wrong_hash.json()["code"] == "EXECUTION_LOCK_MISMATCH"
        for changed in (None, ask["lock"] | {"id": "other"}, ask["lock"] | {"spec_hash": SNAPSHOT}):
            invalid = base | {"execution": ask | {"lock": changed}}
            denied = await client.post(jobs_url, json=invalid, headers=ENGINE_KEY)
            assert denied.status_code == 409, denied.text
        assert (await client.post(CLAIM, headers=node_headers)).status_code == 204

        previous = "genesis"
        execution_ask = ask
        for op in ("prelude", "program"):
            queued = await client.post(
                jobs_url, json=base | {"execution": execution_ask}, headers=ENGINE_KEY
            )
            assert queued.status_code == 201, queued.text
            job_id = queued.json()["job_id"]
            assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 204
            assert (await client.post(CLAIM, headers=bearer(other_token))).status_code == 204
            claimed = await client.post(CLAIM, headers=node_headers)
            assert claimed.status_code == 200, claimed.text
            claimed_job = claimed.json()
            assert claimed_job["job_id"] == job_id
            assert claimed_job["request"]["execution"]["lock"] == ask["lock"]
            assert claimed_job["request"]["execution"]["op"] == op
            hold = await client.post(
                f"{INTERNAL_RUNNER}/jobs/{job_id}/review",
                json={"state": "pending"},
                headers=node_headers,
            )
            assert hold.status_code == 200

            wire = fixture["results"][op]
            original = wire["receipt"]
            rust_key.verify(
                bytes.fromhex(original["signature"]),
                b"logos-local-node/receipt/v1\0" + original["body_json"].encode(),
            )
            if op == "prelude":
                # The Rust wire fixture has no rehearsal entries. Sign a successful synthetic
                # rehearsal with the paired test key so the next ask follows a clean prelude.
                rehearsal = [{"hypothesis_id": "H1", "answer_equal": True, "golden_equal": True}]
                body = json.loads(original["body_json"])
                body["result"]["rehearsal"] = rehearsal
                original = {**original, "body_json": json.dumps(body)}
                wire = {**wire, "execution": {**wire["execution"], "rehearsal": rehearsal}}
            receipt = _execution_receipt(paired, original, job_id, previous)
            result_url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
            tampered = receipt | {"body_json": receipt["body_json"].replace(SNAPSHOT, "0" * 64)}
            wrong_scope = _execution_receipt(
                paired,
                original,
                job_id,
                previous,
                row_scope="whole" if op == "program" else "confirmation",
            )
            wrong_job = _execution_receipt(paired, original, str(uuid4()), previous)
            for invalid in (tampered, wrong_scope, wrong_job):
                denied = await client.post(
                    result_url, json=wire | {"receipt": invalid}, headers=node_headers
                )
                assert denied.status_code == 422, denied.text
            reviews = (await client.get(reviews_url)).json()["data"]
            assert [r["review_state"] for r in reviews if r["job_id"] == job_id] == ["pending"]

            payload = wire | {"receipt": receipt, "execution": {"unsigned": "canary"}}
            done = await client.post(result_url, json=payload, headers=node_headers)
            assert done.status_code == 200, done.text
            previous = done.json()["ack"]["entry_hash"]
            retry = await client.post(result_url, json=payload, headers=node_headers)
            assert retry.status_code == 200 and retry.json() == done.json()
            polled = await client.get(f"{jobs_url}/{job_id}", headers=ENGINE_KEY)
            answer = polled.json()["result"]["execution"]
            assert answer == wire["execution"]
            if op == "prelude":
                assert answer["lock_check"] == []
                (rehearsal_result,) = answer["rehearsal"]
                assert rehearsal_result["answer_equal"] and rehearsal_result["golden_equal"]
                execution_ask = ask | {
                    "op": "program",
                    "program": ask["plan"]["hypotheses"][0]["program"],
                    "card": answer["cards"]["H1"],
                }
            reviews = (await client.get(reviews_url)).json()["data"]
            assert [r["review_state"] for r in reviews if r["job_id"] == job_id] == ["resolved"]

        runner_id = (await client.get(runners_url)).json()["data"][0]["id"]
        ledger = (await client.get(f"{runners_url}/{runner_id}/releases")).json()["data"]
        assert [item["result"] for item in ledger] == [{}, {}]


def _execution_receipt(paired, original, job_id, previous, **job_overrides):
    """Bind a Rust-sanitized answer to the identifiers assigned by the test database."""
    body = json.loads(original["body_json"])
    body["node_id"] = NODE_ID
    body["release_id"] = hashlib.sha256(
        f"logos-local-release/v1\0{NODE_ID}\0{job_id}".encode()
    ).hexdigest()
    body["previous_hash"] = previous
    body["job"].update(
        job_id=job_id,
        project_id=str(paired.run.project_id),
        dataset_version_id=paired.version_id,
        **job_overrides,
    )
    text = json.dumps(body, separators=(",", ":"))
    signature = paired.key.sign(b"logos-local-node/receipt/v1\0" + text.encode()).hex()
    return {"body_json": text, "signature": signature}


async def test_a_profile_receipt_rebuilds_the_job_and_version_card_and_rejects_column_mismatch(
    paired,
):
    from pathlib import Path

    from management.datasets.models import DatasetVersion
    from management.datasets.service import _version_item

    card = json.loads((Path(__file__).parents[2] / "fakes" / "data_card_receipt.json").read_text())[
        "result"
    ]
    async with paired.harness.client() as client:
        version = await paired.db.get(DatasetVersion, UUID(paired.version_id))
        version.column_names = ["shared", "v2", "v3", "v4", "v5"]
        version.row_count = 1200
        await paired.db.commit()
        sent = await client.post(
            f"/api/v1/internal/engines/{paired.stage.engine_key}/runs/{paired.stage.id}/jobs",
            json={
                "kind": "profile",
                "dataset_version_id": paired.version_id,
                "snapshot_sha256": SNAPSHOT,
                "profile": {"filename": "ignored.csv", "options": {}},
            },
            headers=ENGINE_KEY,
        )
        assert sent.status_code == 201, sent.text
        claimed = await client.post(CLAIM, headers=bearer(paired.token))
        job_id = claimed.json()["job_id"]
        args = (paired.key, job_id, str(paired.run.project_id), paired.version_id, "genesis")
        url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
        short = dict(card, variables=card["variables"][:2])
        refused = await client.post(
            url, json=signed_result(*args, released=(2, short, None)), headers=bearer(paired.token)
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["code"] == "RECEIPT_INVALID"
        # Even a valid, unsigned profile is replaced by the profile rebuilt from the receipt.
        from management.runners.releases import released_profile

        node_profile = released_profile({"result": card}, version).model_dump(mode="json")
        node_profile["variables"][0]["label"] = "unsigned canary"
        node_profile["report"]["gaps"] = ["unsigned canary"]
        payload = signed_result(*args, released=(2, card, None))
        payload["profile"] = node_profile
        done = await client.post(url, json=payload, headers=bearer(paired.token))
        assert done.status_code == 200, done.text
        again = await client.post(url, json=payload, headers=bearer(paired.token))
        assert again.json()["ack"] == done.json()["ack"]
        await paired.db.refresh(version)
        job = await paired.db.get(RunnerJob, UUID(job_id))
        assert job.result["profile"] == version.local_card
        assert "unsigned canary" not in json.dumps(job.result)
        assert version.local_card["variables"][0]["name"] == "shared"
        assert _version_item(version).local_card.variables[0].name == "shared"
        rows = list(await paired.db.scalars(select(RunnerRelease)))
        assert len(rows) == 1 and rows[0].result["profile"] == version.local_card
        await login(paired.harness, client, uid="owner", email="owner@example.com")
        listed = await client.get(
            f"{PROJECTS}/{paired.run.project_id}/datasets/{version.dataset_id}/versions"
        )
        assert listed.status_code == 200, listed.text
        assert listed.json()["data"][0]["local_card"] == version.local_card


async def test_a_prelude_receipt_rebuilds_multiple_answers_and_rejects_mismatched_calls(paired):
    from copy import deepcopy
    from pathlib import Path

    from management.datasets.models import DatasetVersion
    from management.runners.releases import released_table

    fixture = Path(__file__).parents[2] / "fakes" / "prelude_core_receipt.json"
    core = json.loads(fixture.read_text())
    async with paired.harness.client() as client:
        version = await paired.db.get(DatasetVersion, UUID(paired.version_id))
        version.column_names = ["shared", "v2"]
        await paired.db.commit()
        sent = await client.post(
            f"/api/v1/internal/engines/{paired.stage.engine_key}/runs/{paired.stage.id}/jobs",
            json={
                "kind": "table", "dataset_version_id": paired.version_id,
                "snapshot_sha256": SNAPSHOT,
                "table": {"filename": "d.csv", "calls": [
                    {"op": "quality", "args": {"min_cell": 5}},
                    {"op": "keys", "args": {"columns": ["shared"]}}, {"op": "hash"},
                ]},
            }, headers=ENGINE_KEY,
        )
        assert sent.status_code == 201, sent.text
        claimed = await client.post(CLAIM, headers=bearer(paired.token))
        job_id = claimed.json()["job_id"]
        args = (paired.key, job_id, str(paired.run.project_id), paired.version_id, "genesis")
        url = f"{INTERNAL_RUNNER}/jobs/{job_id}/result"
        invalid = []
        wrong_position = deepcopy(core)
        wrong_position["answers"][0]["columns"][0]["p"] = 2
        invalid.append(wrong_position)
        missing_column = deepcopy(core)
        missing_column["answers"][0]["columns"].pop()
        invalid.append(missing_column)
        wrong_key = deepcopy(core)
        wrong_key["answers"][1]["keys"][0]["p"] = 1
        invalid.append(wrong_key)
        wrong_count = deepcopy(core)
        wrong_count["answers"][0]["duplicate_rows"] = 3
        invalid.append(wrong_count)
        invalid.append(dict(core, answers=list(reversed(core["answers"]))))
        for bad in invalid:
            refused = await client.post(
                url,
                json=signed_result(*args, released=(2, bad, None)),
                headers=bearer(paired.token),
            )
            assert refused.status_code == 422, refused.text
            assert refused.json()["code"] == "RECEIPT_INVALID"
        payload = signed_result(*args, released=(2, core, [{"canary": "unsigned"}]))
        done = await client.post(url, json=payload, headers=bearer(paired.token))
        assert done.status_code == 200, done.text
        again = await client.post(url, json=payload, headers=bearer(paired.token))
        assert again.json()["ack"] == done.json()["ack"]
        job = await paired.db.get(RunnerJob, UUID(job_id))
        expected = released_table({"version": 2, "result": core}, version)
        assert job.result["table"] == expected
        rows = list(await paired.db.scalars(select(RunnerRelease)))
        assert rows[0].result == {"table": expected}
        assert "canary" not in json.dumps(job.result)
