"""The models a run's stages used, as the replication package names them: provider and model id
of each role, never a key or a gateway address."""

import json

from management.research.jobs.stage_models import from_snapshots

PLANTED_KEY = "sk-planted-0123456789"
GATEWAY = "https://gateway.invalid/v1"


def snapshot(stage_model: str, review_model: str) -> dict:
    return {
        "models": {
            "stage": {
                "provider": "openai",
                "model": stage_model,
                "api_key": PLANTED_KEY,
                "base_url": GATEWAY,
            },
            "review": {"provider": "anthropic", "model": review_model, "api_key": PLANTED_KEY},
        },
        "inputs": {},
    }


def test_each_role_of_each_stage_is_listed_with_its_model_id():
    found = from_snapshots(
        [("dataset", snapshot("m-a", "m-b")), ("hypothesis", snapshot("m-c", "m-d"))]
    )
    assert [(u.stage_key, u.role, u.provider, u.model) for u in found] == [
        ("dataset", "review", "anthropic", "m-b"),
        ("dataset", "stage", "openai", "m-a"),
        ("hypothesis", "review", "anthropic", "m-d"),
        ("hypothesis", "stage", "openai", "m-c"),
    ]


def test_no_key_or_gateway_value_of_a_snapshot_is_kept():
    snap = snapshot("m-a", "m-b")
    # positive control: a plain copy of the snapshot holds the planted values
    assert PLANTED_KEY in json.dumps(snap["models"]) and GATEWAY in json.dumps(snap["models"])
    text = json.dumps([u.model_dump(mode="json") for u in from_snapshots([("dataset", snap)])])
    assert PLANTED_KEY not in text and GATEWAY not in text


def test_a_stage_without_models_adds_nothing():
    assert from_snapshots([("dataset", {"inputs": {}}), ("hypothesis", {})]) == []
