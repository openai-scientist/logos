import hashlib
import json

import pytest
from pydantic import ValidationError

from logos_contract import (
    AnalysisPlan,
    DatasetSnapshot,
    HypothesisSet,
    Lock,
    content_hash,
)


def _set(claim_keys, primaries=1):
    return {
        "id": "hs1",
        "version": 1,
        "hypotheses": [
            {
                "statement": f"claim {key}",
                "claim_key": key,
                "claim_type": "association",
                "primary": index < primaries,
                "contribution_type": "extension",
                "origin": "literature",
            }
            for index, key in enumerate(claim_keys)
        ],
    }


def _data_set(**fields):
    raw = _set(["a"])
    raw["hypotheses"][0].update(fields)
    return raw


_INQUIRY = {
    "rivals": [
        {
            "kind": "confounder",
            "statement": "Seniority raises both pay and hours.",
            "columns": ["YearsCode"],
            "card_ids": ["card-1"],
            "distinguishable": True,
            "distinguishing_note": "YearsCode is a column of the table",
        },
        {"kind": "measurement_error", "statement": "Not measurable in this table."},
    ],
    "stakes": {
        "mde": 0.12,
        "mde_scale": "standardised difference",
        "confirmation_rows": 900,
        "p_no_change": 0.4,
        "scenarios": [{"name": "no effect", "changes_understanding": True}],
    },
    "contribution_objective": "Test whether the pay gap holds beyond seniority.",
    "evidence_requirements": ["a seniority column"],
}


def test_a_hypothesis_with_no_inquiry_keeps_the_hash_it_had_without_the_field():
    plain = HypothesisSet.model_validate(_set(["a"]))
    assert "inquiry" not in plain.model_dump(mode="json")["hypotheses"][0]
    asked = HypothesisSet.model_validate(_data_set(inquiry=_INQUIRY))
    assert asked.hypotheses[0].inquiry.rivals[0].kind == "confounder"  # positive control
    assert content_hash(plain) != content_hash(asked)
    # a rival's prediction is kept when stated and left out, with the hash intact, when empty
    said = "the unadjusted slope is near 0 and the slope within age bands is positive"
    rivals = [{**_INQUIRY["rivals"][0], "prediction": said}, _INQUIRY["rivals"][1]]
    predicted = HypothesisSet.model_validate(_data_set(inquiry={**_INQUIRY, "rivals": rivals}))
    first, second = predicted.model_dump(mode="json")["hypotheses"][0]["inquiry"]["rivals"]
    assert first["prediction"] == said and "prediction" not in second


def _snapshot(order="ab"):
    roles = {"a": "primary", "b": "enrichment"}
    keys = list(order)
    return DatasetSnapshot.model_validate(
        {
            "id": "ds1",
            "version": 1,
            "pinned": {k: "h" for k in keys},
            "source_roles": {k: roles[k] for k in keys},
            "fitness": "fit",
        }
    )


def test_hypothesis_set_needs_one_hypothesis_distinct_claims_and_one_primary():
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=[]))
    assert len(HypothesisSet.model_validate(_set(claim_keys=["a"])).hypotheses) == 1
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=["a", "a"]))
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=["a", "b"], primaries=0))
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=["a", "b"], primaries=2))
    assert len(HypothesisSet.model_validate(_set(claim_keys=["a", "b"])).hypotheses) == 2


def test_content_hash_is_stable_across_key_order():
    assert content_hash(_snapshot(order="ab")) == content_hash(_snapshot(order="ba"))
    assert len(content_hash(_snapshot())) == 64


def test_a_plan_that_sets_nothing_aside_keeps_the_hash_it_had_without_the_field():
    plan = AnalysisPlan(id="p1", version=1)
    without = {k: v for k, v in plan.model_dump(mode="json").items() if k != "set_aside"}
    canonical = json.dumps(without, sort_keys=True, separators=(",", ":"))
    assert content_hash(plan) == hashlib.sha256(canonical.encode()).hexdigest()
    aside = AnalysisPlan(id="p1", version=1, set_aside=[{"id": "H3", "reason": "no rows"}])
    assert content_hash(aside) != content_hash(plan)


_LOCK = {
    "id": "lock1",
    "version": 1,
    "spec_hash": "a",
    "program_hash": "b",
    "golden_outputs_hash": "c",
    "snapshot_version": 1,
    "split_digest": "d",
    "locked_by": "researcher",
    "locked_at": "2026-01-01T00:00:00Z",
}


def test_a_lock_without_forecasts_parses_and_keeps_its_hash():
    lock = Lock.model_validate(_LOCK)
    assert lock.forecasts == []
    assert "forecasts" not in lock.model_dump(mode="json")
    assert content_hash(lock) == content_hash(Lock.model_validate(_LOCK | {"forecasts": []}))
