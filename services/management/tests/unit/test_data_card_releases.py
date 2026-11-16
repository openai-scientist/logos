"""Signed Local Node data cards are validated and reconstructed without cell labels."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from logos_contract import JobResult, NodeReceipt

from management.core.errors import APIError
from management.runners.releases import _valid_result, release_id, released_profile, verify_receipt

FIXTURE = Path(__file__).parents[1] / "fakes" / "data_card_receipt.json"


@pytest.fixture
def body():
    return json.loads(FIXTURE.read_text())


def test_the_real_node_card_shape_and_independently_rounded_split_are_accepted(body):
    assert _valid_result(2, body["result"])
    assert body["result"]["split"]["n_exploration"] == 350
    assert body["result"]["split"]["n_confirmation"] == 840
    assert body["result"]["n_rows"] == 1200


@pytest.mark.parametrize(
    "change",
    [
        {"label": "canary"},
        {"nv": 1199},
        {"nm": -10},
        {"p": 1},
        {"p": False},
        {"nd": 11},
        {"mean": 2},
        {"f": ["canary"]},
        {"r": "canary"},
        {"f": [{}]},
        {"m": []},
        {"sd": float("nan")},
    ],
)
def test_a_card_rejects_extra_fields_unrounded_counts_positions_and_non_enums(body, change):
    body["result"]["variables"][0].update(change)
    assert not _valid_result(2, body["result"])


@pytest.mark.parametrize(
    "change",
    [
        {"n_rows": 1199},
        {"n_rows": 90},
        {"limits": ["node_floor"]},
        {"limits": ["node_floor", "levels_withheld", "quantiles_withheld", "canary"]},
        {"variables": []},
        {"format": "canary"},
        {"unexpected": 1},
    ],
)
def test_a_card_rejects_invalid_table_metadata(body, change):
    body["result"].update(change)
    assert not _valid_result(2, body["result"])


@pytest.mark.parametrize(
    "change",
    [
        {"n_exploration": 359},
        {"n_confirmation": 900},
        {"seed": True},
        {"unit_position": 0},
        {"exploration_fraction": 1},
        {"mask_sha256": "canary"},
        {"method": "by_unit", "unit_position": 5},
        {"extra": 0},
    ],
)
def test_a_card_rejects_invalid_split_fields(body, change):
    body["result"]["split"].update(change)
    assert not _valid_result(2, body["result"])


def test_profile_names_source_and_disclosure_come_from_registered_metadata(body):
    version = SimpleNamespace(
        id=uuid4(),
        column_names=["shared", "v2", "v3", "v4", "v5"],
        original_filename="registered.csv",
        sha256="a" * 64,
        size_bytes=100,
        disclosure="strict",
    )
    body["result"]["split"].update(method="by_unit", unit_position=1)
    body["result"]["variables"][4]["k"] = "multi_response"
    profile = released_profile(body, version)
    assert [v.name for v in profile.variables] == version.column_names
    assert profile.split.unit_column == "v2"
    assert profile.report.source.filename == "registered.csv"
    assert profile.report.source.sha256 == "a" * 64
    assert profile.report.source.dataset_version_id == str(version.id)
    assert profile.disclosure == "strict"
    assert all("levels_withheld" in v.flags for v in profile.variables)
    assert all(
        v.values == [] and v.missing_values == [] and v.label is None and v.summary.median is None
        for v in profile.variables
    )
    assert profile.variables[3].summary.mean == 18
    assert profile.variables[4].delimiter is None
    version.column_names = []
    assert released_profile(body, version).variables[0].name == "v1"


def test_a_signed_profile_ignores_unsigned_profile_and_requires_the_paired_key(body):
    key = Ed25519PrivateKey.generate()
    runner = SimpleNamespace(
        node_id=body["node_id"],
        project_id=body["job"]["project_id"],
        public_key=key.public_key().public_bytes_raw().hex(),
    )
    job = SimpleNamespace(
        id=body["job"]["job_id"],
        dataset_version_id=body["job"]["dataset_version_id"],
        request={
            "kind": "profile",
            "profile": {"variables": []},
            "snapshot_sha256": body["job"]["snapshot_sha256"],
        },
    )
    body["release_id"] = release_id(runner.node_id, job.id)
    text = json.dumps(body, separators=(",", ":"))
    result = JobResult(
        status="done",
        runner_version="node",
        receipt=NodeReceipt(
            body_json=text,
            signature=key.sign(b"logos-local-node/receipt/v1\0" + text.encode()).hex(),
        ),
    )
    assert verify_receipt(runner, job, result) == body
    runner.public_key = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
    with pytest.raises(APIError):
        verify_receipt(runner, job, result)
    runner.public_key = key.public_key().public_bytes_raw().hex()
    job.request = copy.deepcopy(job.request)
    job.request["profile"]["variables"] = [{"name": "a"}]
    with pytest.raises(APIError):
        verify_receipt(runner, job, result)


def test_distinct_rounding_can_round_up_past_the_floored_row_count(body):
    body["result"]["variables"][0]["nd"] = 1210
    assert _valid_result(2, body["result"])


def test_large_nonfinite_statistics_are_rejected_without_overflow(body):
    body["result"]["variables"][3]["mean"] = 10**1000
    assert not _valid_result(2, body["result"])
