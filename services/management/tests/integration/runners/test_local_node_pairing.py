"""A signed-in Local Node signs releases and holds results for review."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import SecretStr
from sqlalchemy import select

from management.research.jobs.models import RunnerJob
from management.runners.models import RunnerRelease
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline
from tests.helpers.runners import (
    CLAIM,
    DATASETS,
    ENGINE_KEY,
    INTERNAL_RUNNER,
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
