"""Capability manifests and computation refusals stay bounded and machine readable."""

import pytest
from pydantic import ValidationError

from logos_contract import CapabilityManifest, JobResult, NodeFamily


def manifest(**changes):
    return {
        "node_version": "0.1.0",
        "families": [],
        "floors": {"min_cell": 5, "k_min": 5},
        "isolation": "appcontainer",
    } | changes


def family(**changes):
    return {
        "family": "table_quality",
        "kind": "table",
        "op": "quality",
        "scopes": ["whole"],
    } | changes


def test_manifest_round_trips_with_defaults_and_bounded_families():
    value = CapabilityManifest.model_validate(manifest(families=[family()]))
    assert value.contract_version == "1"
    assert value.families[0].max_calls == 1
    assert value.runtime_pin_sha256 is None
    assert CapabilityManifest.model_validate_json(value.model_dump_json()) == value


def test_manifest_carries_the_complete_counts_family():
    complete = family(family="complete_counts", op="complete", max_calls=1)
    value = CapabilityManifest.model_validate(manifest(families=[complete]))
    assert value.model_dump()["families"] == [complete]


@pytest.mark.parametrize(
    "changes",
    [
        {"contract_version": "2"},
        {"node_version": "x" * 65},
        {"families": [family()] * 65},
        {"floors": {"other": 5}},
        {"isolation": "docker"},
        {"runtime_pin_sha256": "A" * 64},
        {"path": "forbidden"},
    ],
)
def test_manifest_rejects_unknown_fields_and_values(changes):
    with pytest.raises(ValidationError):
        CapabilityManifest.model_validate(manifest(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"family": "A"},
        {"family": "x" * 65},
        {"kind": "other"},
        {"scopes": ["private"]},
        {"max_calls": 0},
        {"max_calls": 17},
        {"hostname": "forbidden"},
    ],
)
def test_family_rejects_unbounded_or_unknown_values(changes):
    with pytest.raises(ValidationError):
        NodeFamily.model_validate(family(**changes))


def test_budget_exhaustion_is_a_computation_refusal():
    assert (
        JobResult(status="not_computed", error="budget_exhausted", runner_version="0").error
        == "budget_exhausted"
    )


@pytest.mark.parametrize("reason", [None, "private cell value", "timeout in poll"])
def test_a_computation_refusal_requires_a_fixed_reason(reason):
    with pytest.raises(ValidationError):
        JobResult(status="not_computed", error=reason, runner_version="0")


def test_a_technical_failure_keeps_its_existing_error_shape():
    assert (
        JobResult(status="failed_technical", error="timeout in poll", runner_version="0").error
        == "timeout in poll"
    )


def test_manifest_carries_the_experiment_design_table_families():
    from logos_contract.jobs import DESIGN_NODE_FAMILY_FOR

    entries = [
        family(family=name, op=op, max_calls=1, scopes=["whole", "exploration", "reserve"])
        for op, name in DESIGN_NODE_FAMILY_FOR.items()
    ]
    value = CapabilityManifest.model_validate(manifest(families=entries))
    assert value.model_dump()["families"] == entries
    assert {entry["op"] for entry in entries} == {
        "relations",
        "covariate_screen",
        "collinearity",
        "unit_icc",
    }
    assert {entry["family"] for entry in entries} == {
        "design_relations",
        "covariate_screen",
        "collinearity",
        "unit_icc",
    }
