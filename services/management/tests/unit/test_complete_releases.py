"""Complete-count receipts bind the signed aggregates to the job's registered columns."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from logos_contract import JobResult

from management.core.errors import APIError
from management.runners.releases import (
    RECEIPT_DOMAIN,
    _complete_for_job,
    _valid_result,
    release_id,
    released_table,
    verify_receipt,
)


def test_complete_receipt_verification_and_reconstruction():
    key = Ed25519PrivateKey.generate()
    runner = SimpleNamespace(
        node_id=str(uuid4()),
        project_id=uuid4(),
        public_key=key.public_key().public_bytes_raw().hex(),
    )
    parts = {"confirmation": 1.0}
    sha = "b" * 64
    args = {"groups": [["shared"]], "distinct": ["shared"], "split": {"fractions": parts}}
    job = SimpleNamespace(
        id=uuid4(),
        dataset_version_id=uuid4(),
        request={
            "kind": "table",
            "snapshot_sha256": sha,
            "table": {"calls": [{"op": "complete", "args": args}]},
        },
    )
    signed = {
        "family": "complete_counts",
        "rows": 130,
        "complete": [120],
        "per_level": {},
        "distinct": {"v1": 1},
        "filled": {"v1": 120},
        "within": {},
        "parts": {"confirmation": 130},
        "mask_digest": "a" * 64,
    }
    body = {
        "version": 2,
        "node_id": str(runner.node_id),
        "release_id": release_id(str(runner.node_id), str(job.id)),
        "job": {
            "job_id": str(job.id),
            "project_id": str(runner.project_id),
            "dataset_version_id": str(job.dataset_version_id),
            "snapshot_sha256": sha,
            "row_scope": "whole",
        },
        "result": signed,
    }
    text = json.dumps(body)
    wire = JobResult(
        status="done",
        runner_version="test",
        table=released_table(body),
        receipt={"body_json": text, "signature": key.sign(RECEIPT_DOMAIN + text.encode()).hex()},
    )
    assert verify_receipt(runner, job, wire) == body
    version = SimpleNamespace(column_names=["shared", "another"])
    table = _complete_for_job(signed, args, version)
    assert table[0]["distinct"] == {"shared": 1}
    assert table[0]["overlap"] == {"units": 0, "copies": 0}

    assert not _valid_result(2, {**signed, "complete": [3]}, 2)
    assert not _valid_result(2, {**signed, "statistics": {"secret": 20}}, 2)
    with pytest.raises(APIError):
        _complete_for_job(signed, {**args, "distinct": ["another"]}, version)
    with pytest.raises(APIError):
        verify_receipt(runner, job, wire.model_copy(update={"table": table}))
