"""The Hypothesis scan receipt is bound to its ordered batch and split."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from logos_contract import JobResult

from management.core.errors import APIError
from management.runners import exposure_releases, releases


@pytest.mark.asyncio
async def test_exposure_scan_receipt_restores_ordered_names_and_refuses_tampering():
    key = Ed25519PrivateKey.generate()
    runner = SimpleNamespace(
        id=uuid4(),
        node_id=str(uuid4()),
        project_id=uuid4(),
        public_key=key.public_key().public_bytes_raw().hex(),
        device_id=None,
        ledger_base_sequence=0,
        ledger_base_hash=None,
    )
    sha = "a" * 64
    args = {
        "outcomes": ["score"],
        "exposures": ["hours"],
        "min_rows": 30,
        "min_cell": 5,
        "mask_digest": "b" * 64,
        "rows": {
            "seed_sha256": sha,
            "parts": ["exploration"],
            "fractions": {"exploration": 0.4, "confirmation": 0.5, "reserve": 0.1},
        },
    }
    job = SimpleNamespace(
        id=uuid4(),
        dataset_version_id=uuid4(),
        engine_key="hypothesis",
        request={
            "kind": "table",
            "snapshot_sha256": sha,
            "table": {
                "calls": [
                    {"op": "exposure_scan", "args": args},
                    {"op": "exposure_scan", "args": {**args, "exposures": ["arm"]}},
                ]
            },
        },
    )
    numeric = {
        "outcome": "v1",
        "exposure": "v2",
        "estimate": {"abs": 2.99, "negative": False},
        "se": 0.1,
        "effect": 0.9,
        "p_value": 0.001,
        "n": 120,
    }
    categorical = {
        **numeric,
        "exposure": "v3",
        "estimate": None,
        "se": None,
        "levels": 2,
        "statistic": 30.33,
    }
    answers = [
        {"exposure_scan": {"tests": [test], "skipped": 0, "n_rows": 120}}
        for test in (numeric, categorical)
    ]

    def signed(table, scope="exploration"):
        body = {
            "version": 2,
            "release_id": releases.release_id(runner.node_id, str(job.id)),
            "node_id": runner.node_id,
            "job": {
                "job_id": str(job.id),
                "stage": "hypothesis",
                "row_scope": scope,
                "project_id": str(runner.project_id),
                "dataset_version_id": str(job.dataset_version_id),
                "snapshot_sha256": sha,
                "request_sha256": "c" * 64,
            },
            "result": {"family": "exposure_scan", "answers": table},
            "previous_hash": "genesis",
            "runtime_sha256": "d" * 64,
        }
        text = json.dumps(body, separators=(",", ":"))
        return JobResult(
            status="done",
            runner_version="local-node/0.1.0",
            table=table,
            receipt={
                "body_json": text,
                "signature": key.sign(releases.RECEIPT_DOMAIN + text.encode()).hex(),
            },
        )

    class Ledger:
        async def get(self, _model, version):
            assert version == job.dataset_version_id
            return SimpleNamespace(sha256=sha, column_names=["score", "hours", "arm"])

        async def scalar(self, _query):
            return None

        def add(self, _release):
            pass

        async def flush(self):
            pass

    record = await releases.append(Ledger(), runner, job, signed(answers))
    assert [a["exposure_scan"]["tests"][0]["exposure"] for a in record.result["table"]] == [
        "hours",
        "arm",
    ]
    with pytest.raises(APIError):
        await releases.append(Ledger(), runner, job, signed(answers[::-1]))
    with pytest.raises(APIError):
        releases.verify_receipt(runner, job, signed(answers, "confirmation"))
    with pytest.raises(APIError):
        releases.verify_receipt(
            runner, job, signed(answers).model_copy(update={"table": answers[::-1]})
        )
    invalid = {**numeric, "raw_value": "CANARY"}
    assert not exposure_releases.valid_result(
        {
            "family": "exposure_scan",
            "answers": [{"exposure_scan": {"tests": [invalid], "skipped": 0, "n_rows": 120}}],
        }
    )
    args["rows"]["parts"] = ["reserve"]
    with pytest.raises(APIError):
        releases.verify_receipt(runner, job, signed(answers))
