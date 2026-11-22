"""Signed design table answers are checked before registered names are restored."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from logos_contract import JobResult

from management.core.errors import APIError
from management.runners.design_releases import restore_names
from management.runners.releases import (
    RECEIPT_DOMAIN,
    _valid_result,
    release_id,
    released_table,
    validate_exploration_failure,
    verify_receipt,
)

EXPOSURE = {"name": "shared", "kind": "numeric"}
COVARIATE = {"name": "other", "kind": "categorical"}
CASES = [
    (
        "relations",
        "design_relations",
        {"columns": [COVARIATE], "max_levels": 30, "min_cell": 5},
        {
            "n": 130,
            "complete": 130,
            "columns": {
                "v2": {
                    "kind": "categorical",
                    "n_missing": None,
                    "levels": [{"label": "Group A", "count": 60}],
                    "merged": {"levels": 1, "count": 70},
                }
            },
            "correlation": {"columns": [], "n_min": 0, "matrix": [], "method": "spearman"},
        },
    ),
    (
        "covariate_screen",
        "covariate_screen",
        {"exposure": EXPOSURE, "candidates": [COVARIATE], "max_levels": 30, "min_cell": 5},
        {
            "covariate_screen": {
                "exposure": "v1",
                "tests": [{"column": "v2", "p_value": 0.031, "n": 120}],
                "skipped": [],
            }
        },
    ),
    (
        "collinearity",
        "collinearity",
        {"exposure": EXPOSURE, "covariates": [COVARIATE], "max_levels": 30, "min_cell": 5},
        {"collinearity": {"n": 130, "vif": [{"column": "v2", "vif": 1.24}], "skipped": []}},
    ),
    (
        "unit_icc",
        "unit_icc",
        {"column": EXPOSURE, "unit": "other", "max_levels": 30},
        {"unit_icc": {"column": "v1", "unit": "v2", "n_units": 10, "n_rows": 130, "icc": 0.4}},
    ),
]


@pytest.mark.parametrize(("op", "family", "args", "answer"), CASES)
def test_design_receipt_binds_the_family_and_restores_only_requested_columns(
    op, family, args, answer
):
    key = Ed25519PrivateKey.generate()
    runner = SimpleNamespace(
        node_id=str(uuid4()),
        project_id=uuid4(),
        public_key=key.public_key().public_bytes_raw().hex(),
    )
    sha = "b" * 64
    job = SimpleNamespace(
        id=uuid4(),
        dataset_version_id=uuid4(),
        engine_key="experiment_design",
        request={
            "kind": "table",
            "snapshot_sha256": sha,
            "table": {"calls": [{"op": op, "args": args}]},
        },
    )
    signed = {"family": family, "answer": answer}
    body = {
        "version": 2,
        "node_id": runner.node_id,
        "release_id": release_id(runner.node_id, str(job.id)),
        "job": {
            "job_id": str(job.id),
            "project_id": str(runner.project_id),
            "dataset_version_id": str(job.dataset_version_id),
            "snapshot_sha256": sha,
            "stage": job.engine_key,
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
    restored = restore_names(signed, args, ["shared", "other"])
    assert "v1" not in json.dumps(restored) and "v2" not in json.dumps(restored)
    with pytest.raises(ValueError):
        restore_names(signed, args, ["shared", "untargeted"])
    with pytest.raises(APIError):
        verify_receipt(runner, job, wire.model_copy(update={"table": [restored]}))
    assert not _valid_result(2, {**signed, "answer": {**answer, "unexpected": "row"}})
    job.engine_key = "dataset"
    with pytest.raises(APIError):
        verify_receipt(runner, job, wire)


def test_design_relations_rejects_small_counts_and_unsafe_level_labels():
    _, family, _, answer = CASES[0]
    for label, count in [("Group A", 2), ("hidden@example.test", 10), ("12345678", 10)]:
        column = {**answer["columns"]["v2"], "levels": [{"label": label, "count": count}]}
        invalid = {**answer, "columns": {"v2": column}}
        assert not _valid_result(2, {"family": family, "answer": invalid})


def test_leakage_receipt_verifies_scope_shape_and_registered_columns():
    from logos_contract.jobs import LEAKAGE_FLAG, LEAKAGE_NODE_FAMILY

    key = Ed25519PrivateKey.generate()
    runner = SimpleNamespace(
        node_id=str(uuid4()),
        project_id=uuid4(),
        public_key=key.public_key().public_bytes_raw().hex(),
    )
    sha = "a" * 64
    args = {
        "outcome": "final_score",
        "columns": ["candidate"],
        "threshold": 0.95,
        "mask_digest": "b" * 64,
        "rows": {
            "parts": ["exploration"],
            "seed_sha256": sha,
            "fractions": {"exploration": 0.3, "confirmation": 0.7},
        },
    }
    job = SimpleNamespace(
        id=uuid4(),
        dataset_version_id=uuid4(),
        engine_key="dataset",
        request={
            "kind": "table",
            "snapshot_sha256": sha,
            "table": {"calls": [{"op": "leakage", "args": args}]},
        },
    )
    signed = {
        "family": LEAKAGE_NODE_FAMILY,
        "answer": {"flags": [{"column": "v2", "flag": LEAKAGE_FLAG}]},
    }
    digest = {
        "job_id": str(job.id),
        "project_id": str(runner.project_id),
        "dataset_version_id": str(job.dataset_version_id),
        "snapshot_sha256": sha,
        "stage": "dataset",
        "row_scope": "exploration",
        "request_sha256": "c" * 64,
    }

    def wire(result, **scope):
        body = {
            "version": 2,
            "node_id": runner.node_id,
            "release_id": release_id(runner.node_id, str(job.id)),
            "job": digest | scope,
            "runtime_sha256": "d" * 64,
            "previous_hash": "genesis",
            "result": result,
        }
        text = json.dumps(body)
        signature = key.sign(RECEIPT_DOMAIN + text.encode()).hex()
        return JobResult(
            status="done",
            runner_version="test",
            table=released_table(body),
            receipt={"body_json": text, "signature": signature},
        )

    original = wire(signed)
    verified = verify_receipt(runner, job, original)
    assert restore_names(verified["result"], args, ["final_score", "candidate"]) == {
        "flags": [{"column": "candidate", "flag": LEAKAGE_FLAG}]
    }
    with pytest.raises(ValueError, match="requested columns"):
        restore_names(signed, args, ["final_score", "untargeted"])
    with pytest.raises(ValueError, match="column position"):
        restore_names(signed, args, ["final_score"])
    for scope in [{"row_scope": "confirmation"}, {"stage": "experiment_design"}]:
        with pytest.raises(APIError):
            verify_receipt(runner, job, wire(signed, **scope))
    entry = signed["answer"]["flags"][0]
    for flags in [
        [entry, entry],
        [entry | {"association": 1}],
        [entry | {"column": "final_score"}],
    ]:
        with pytest.raises(APIError):
            verify_receipt(runner, job, wire(signed | {"answer": {"flags": flags}}))
    with pytest.raises(APIError):
        verify_receipt(runner, job, original.model_copy(update={"table": [{"flags": []}]}))
    failure = JobResult(
        status="not_computed", error="split_mismatch", runner_version="local-node/0.1.0"
    )
    validate_exploration_failure(job, failure)
    with pytest.raises(APIError):
        validate_exploration_failure(job, failure.model_copy(update={"table": [{"raw": "canary"}]}))
    args["rows"]["parts"] = ["confirmation"]
    with pytest.raises(APIError):
        verify_receipt(runner, job, original)
